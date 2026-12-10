"""Gradient Boosted Decision Tree (GBDT) Baselines & Model Benchmarking Suite.

Milestone 3 module for the Deep Learning Fraud Detection Engine.
Provides tuned XGBoost and LightGBM baseline classifiers with extreme class
imbalance weighting, early stopping, model serialization/deserialization,
and a comprehensive multi-model benchmarking suite evaluating PR-AUC, ROC-AUC,
F1-scores, business cost matrix, and inference latency.
"""

from __future__ import annotations

import os
from pathlib import Path
import time
from typing import Any, Callable, Dict, List, Optional, Tuple, Union
import warnings

import joblib
import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.metrics import (
    average_precision_score,
    confusion_matrix,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)
import torch
import xgboost as xgb

# Authoritative class imbalance ratio: 199,020 legitimate / 344 fraud
DEFAULT_SCALE_POS_WEIGHT: float = 578.55
DEFAULT_C_FN: float = 500.0  # Cost per false negative ($500 fraud missed)
DEFAULT_C_FP: float = 10.0   # Cost per false positive ($10 customer friction)


def calculate_business_loss(
    y_true: Union[np.ndarray, List[int]],
    y_prob: Union[np.ndarray, List[float]],
    threshold: float = 0.5,
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
) -> float:
    """Calculate enterprise business loss = c_fn * FN + c_fp * FP.

    Args:
        y_true: Ground truth binary labels {0, 1}.
        y_prob: Predicted fraud probabilities in [0.0, 1.0].
        threshold: Decision threshold tau for classification.
        c_fn: Cost penalty for False Negative (default: $500.00).
        c_fp: Cost penalty for False Positive (default: $10.00).

    Returns:
        Total business loss as float.

    Raises:
        ValueError: If array lengths do not match.
    """
    y_true_arr = np.asarray(y_true).astype(int)
    y_prob_arr = np.asarray(y_prob).astype(float)
    if len(y_true_arr) != len(y_prob_arr):
        raise ValueError(
            f"Length mismatch: y_true ({len(y_true_arr)}) vs y_prob ({len(y_prob_arr)})"
        )
    preds = (y_prob_arr >= threshold).astype(int)
    fn = int(np.sum((y_true_arr == 1) & (preds == 0)))
    fp = int(np.sum((y_true_arr == 0) & (preds == 1)))
    return float(c_fn * fn + c_fp * fp)


def find_optimal_threshold(
    y_true: Union[np.ndarray, List[int]],
    y_prob: Union[np.ndarray, List[float]],
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
    num_thresholds: int = 100,
) -> Tuple[float, float, Dict[float, float]]:
    """Find the optimal decision threshold tau* that minimizes business loss.

    Sweeps candidate thresholds in [0.01, 0.99] to find tau* = argmin Loss(tau).

    Args:
        y_true: Ground truth binary labels {0, 1}.
        y_prob: Predicted fraud probabilities in [0.0, 1.0].
        c_fn: Cost penalty for False Negative ($500.00).
        c_fp: Cost penalty for False Positive ($10.00).
        num_thresholds: Number of grid search evaluation points.

    Returns:
        Tuple of (optimal_tau, min_loss, loss_history_dict).
    """
    grid = np.linspace(0.01, 0.99, num_thresholds)
    loss_history: Dict[float, float] = {}
    best_loss = float("inf")
    best_tau = 0.5

    for tau in grid:
        tau_val = float(tau)
        loss = calculate_business_loss(y_true, y_prob, threshold=tau_val, c_fn=c_fn, c_fp=c_fp)
        loss_history[tau_val] = loss
        if loss < best_loss:
            best_loss = loss
            best_tau = tau_val

    return best_tau, best_loss, loss_history


def extract_model_probabilities(
    model: Any,
    X: Union[np.ndarray, torch.Tensor],
) -> np.ndarray:
    """Extract 1D fraud probability predictions from various model paradigms.

    Supports:
    1. Models with `.predict_proba(X)` (GBDT, scikit-learn classifiers).
    2. Autoencoders with `.compute_anomaly_score(X)` (maps MSE reconstruction error to [0, 1]).
    3. PyTorch `nn.Module` forward passes (computes sigmoid of raw logits).
    4. Callables / functions mapping X -> probabilities.

    Args:
        model: Model instance or callable.
        X: Feature matrix of shape (N, D).

    Returns:
        1D NumPy array of fraud probabilities or scores in [0.0, 1.0] of shape (N,).
    """
    # 1. Models with predict_proba
    if hasattr(model, "predict_proba") and callable(model.predict_proba):
        if isinstance(X, torch.Tensor):
            X_input = X.detach().cpu().numpy()
        else:
            X_input = np.asarray(X)
        probs = model.predict_proba(X_input)
        if isinstance(probs, torch.Tensor):
            probs = probs.detach().cpu().numpy()
        probs = np.asarray(probs)
        if probs.ndim == 2 and probs.shape[1] >= 2:
            return probs[:, 1].astype(float)
        elif probs.ndim == 2 and probs.shape[1] == 1:
            return probs.ravel().astype(float)
        return probs.astype(float)

    # 2. PyTorch Anomaly Autoencoders with compute_anomaly_score
    if hasattr(model, "compute_anomaly_score") and callable(model.compute_anomaly_score):
        if not isinstance(X, torch.Tensor):
            X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        else:
            X_tensor = X.float()
        model.eval()
        with torch.no_grad():
            scores = model.compute_anomaly_score(X_tensor)
            if isinstance(scores, torch.Tensor):
                scores = scores.detach().cpu().numpy()
        scores = np.asarray(scores, dtype=float).ravel()
        # Min-max scale anomaly scores into [0, 1] range for threshold alignment
        s_min = float(scores.min())
        s_max = float(scores.max())
        denom = (s_max - s_min) if (s_max - s_min) > 1e-12 else 1.0
        return (scores - s_min) / denom

    # 3. PyTorch nn.Module forward pass returning raw logits
    if isinstance(model, torch.nn.Module):
        if not isinstance(X, torch.Tensor):
            X_tensor = torch.from_numpy(np.asarray(X, dtype=np.float32))
        else:
            X_tensor = X.float()
        model.eval()
        with torch.no_grad():
            logits = model(X_tensor)
            probs = torch.sigmoid(logits).view(-1).cpu().numpy()
        return probs.astype(float)

    # 4. Callable
    if callable(model):
        res = model(X)
        if isinstance(res, torch.Tensor):
            res = res.detach().cpu().numpy()
        res = np.asarray(res)
        if res.ndim == 2 and res.shape[1] >= 2:
            return res[:, 1].astype(float)
        return res.ravel().astype(float)

    raise TypeError(f"Unsupported model type {type(model)}: cannot extract probabilities")


def train_xgboost_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    scale_pos_weight: float = DEFAULT_SCALE_POS_WEIGHT,
    random_state: int = 42,
    max_depth: int = 5,
    learning_rate: float = 0.1,
    n_estimators: int = 100,
    subsample: float = 0.8,
    colsample_bytree: float = 0.8,
    eval_metric: str = "aucpr",
    early_stopping_rounds: Optional[int] = 10,
    **kwargs: Any,
) -> xgb.XGBClassifier:
    """Train a tuned XGBoost baseline classifier for fraud detection.

    Configured according to specifications in ORIGINAL_REQUEST §R2 and PROJECT.md:
    - max_depth: 5
    - learning_rate: 0.1
    - n_estimators: 100
    - subsample: 0.8
    - colsample_bytree: 0.8
    - eval_metric: 'aucpr' (Area Under Precision-Recall Curve)
    - scale_pos_weight: 578.55 (exact class imbalance ratio)
    - early_stopping_rounds: 10 if validation set is provided

    Args:
        X_train: Training feature matrix of shape (N, D).
        y_train: Training binary labels {0, 1} of shape (N,).
        X_val: Optional validation feature matrix of shape (M, D).
        y_val: Optional validation binary labels of shape (M,).
        scale_pos_weight: Weight multiplier for positive class (default: 578.55).
        random_state: Deterministic random seed (default: 42).
        max_depth: Maximum tree depth (default: 5).
        learning_rate: Boosting learning rate (default: 0.1).
        n_estimators: Maximum number of boosting trees (default: 100).
        subsample: Subsample ratio of training instances (default: 0.8).
        colsample_bytree: Subsample ratio of columns per tree (default: 0.8).
        eval_metric: Evaluation metric for early stopping (default: 'aucpr').
        early_stopping_rounds: Early stopping patience if validation set provided (default: 10).
        **kwargs: Additional keyword arguments forwarded to XGBClassifier.

    Returns:
        Fitted xgb.XGBClassifier instance providing .predict_proba(X).
    """
    has_val = (X_val is not None) and (y_val is not None) and (len(X_val) > 0)

    # In XGBoost 1.6+, early_stopping_rounds is passed in constructor
    es_rounds = early_stopping_rounds if (has_val and early_stopping_rounds is not None and early_stopping_rounds > 0) else None

    params: Dict[str, Any] = {
        "max_depth": max_depth,
        "learning_rate": learning_rate,
        "n_estimators": n_estimators,
        "subsample": subsample,
        "colsample_bytree": colsample_bytree,
        "eval_metric": eval_metric,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
    }
    if es_rounds is not None:
        params["early_stopping_rounds"] = es_rounds

    params.update(kwargs)

    clf = xgb.XGBClassifier(**params)

    if has_val:
        clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], verbose=False)
    else:
        clf.fit(X_train, y_train, verbose=False)

    return clf


def train_lightgbm_baseline(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    scale_pos_weight: float = DEFAULT_SCALE_POS_WEIGHT,
    random_state: int = 42,
    num_leaves: int = 31,
    learning_rate: float = 0.05,
    n_estimators: int = 100,
    early_stopping_rounds: Optional[int] = None,
    **kwargs: Any,
) -> lgb.LGBMClassifier:
    """Train a tuned LightGBM baseline classifier for fraud detection.

    Configured according to specifications in ORIGINAL_REQUEST §R2 and PROJECT.md:
    - num_leaves: 31
    - learning_rate: 0.05
    - n_estimators: 100
    - scale_pos_weight: 578.55 (exact class imbalance ratio)
    - early_stopping: Optional early stopping if validation set and rounds are provided.

    Args:
        X_train: Training feature matrix of shape (N, D).
        y_train: Training binary labels {0, 1} of shape (N,).
        X_val: Optional validation feature matrix of shape (M, D).
        y_val: Optional validation binary labels of shape (M,).
        scale_pos_weight: Weight multiplier for positive class (default: 578.55).
        random_state: Deterministic random seed (default: 42).
        num_leaves: Maximum tree leaves for base learners (default: 31).
        learning_rate: Boosting learning rate (default: 0.05).
        n_estimators: Maximum number of boosting trees (default: 100).
        early_stopping_rounds: Optional early stopping patience rounds.
        **kwargs: Additional keyword arguments forwarded to LGBMClassifier.

    Returns:
        Fitted lgb.LGBMClassifier instance providing .predict_proba(X).
    """
    params: Dict[str, Any] = {
        "num_leaves": num_leaves,
        "learning_rate": learning_rate,
        "n_estimators": n_estimators,
        "scale_pos_weight": scale_pos_weight,
        "random_state": random_state,
        "verbose": -1,
    }
    params.update(kwargs)

    clf = lgb.LGBMClassifier(**params)

    has_val = (X_val is not None) and (y_val is not None) and (len(X_val) > 0)
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        if has_val and early_stopping_rounds is not None and early_stopping_rounds > 0:
            callbacks = [lgb.early_stopping(stopping_rounds=early_stopping_rounds, verbose=False)]
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)], callbacks=callbacks)
        elif has_val:
            clf.fit(X_train, y_train, eval_set=[(X_val, y_val)])
        else:
            clf.fit(X_train, y_train)

    return clf


def save_baseline_model(model: Any, filepath: Union[str, Path]) -> str:
    """Save a trained baseline model to disk via joblib serialization.

    Args:
        model: Trained model object (XGBClassifier, LGBMClassifier, etc.).
        filepath: Destination file path.

    Returns:
        Absolute string path to the saved file.
    """
    path = Path(filepath).resolve()
    path.parent.mkdir(parents=True, exist_ok=True)
    joblib.dump(model, path)
    return str(path)


def load_baseline_model(filepath: Union[str, Path]) -> Any:
    """Load a trained baseline model from disk.

    Args:
        filepath: Path to the saved model file.

    Returns:
        Deserialized model instance.

    Raises:
        FileNotFoundError: If filepath does not exist on disk.
    """
    path = Path(filepath).resolve()
    if not path.exists():
        raise FileNotFoundError(f"Baseline model file not found at: {filepath}")
    return joblib.load(path)


def benchmark_models(
    models_dict: Dict[str, Any],
    X_test: Union[np.ndarray, torch.Tensor],
    y_test: Union[np.ndarray, torch.Tensor],
    c_fn: float = DEFAULT_C_FN,
    c_fp: float = DEFAULT_C_FP,
    num_thresholds: int = 100,
    warmup_samples: int = 64,
) -> pd.DataFrame:
    """Benchmark multiple fraud detection models across key metrics.

    Evaluates models across:
    - PR-AUC (Average Precision)
    - ROC-AUC
    - F1-Score at default threshold 0.50
    - Business Loss at default threshold 0.50 ($500*FN + $10*FP)
    - Precision at default threshold 0.50
    - Recall at default threshold 0.50
    - Optimal Threshold tau* (minimizing business loss)
    - F1-Score at optimal threshold tau*
    - Business Loss at optimal threshold tau*
    - Inference Latency (ms per 1000 samples)

    Args:
        models_dict: Dictionary mapping model names to model instances.
        X_test: Held-out test features of shape (N, D).
        y_test: Held-out test binary labels {0, 1} of shape (N,).
        c_fn: False Negative cost penalty (default: $500.00).
        c_fp: False Positive cost penalty (default: $10.00).
        num_thresholds: Number of grid search points for threshold optimization.
        warmup_samples: Number of warmup samples before latency profiling.

    Returns:
        Structured pandas DataFrame with benchmark comparisons.

    Raises:
        ValueError: If test data is empty or dimensions mismatch.
    """
    if len(X_test) == 0 or len(y_test) == 0:
        raise ValueError("X_test and y_test cannot be empty")
    if len(X_test) != len(y_test):
        raise ValueError(f"Length mismatch: X_test ({len(X_test)}) vs y_test ({len(y_test)})")

    if isinstance(y_test, torch.Tensor):
        y_test_arr = y_test.detach().cpu().numpy().astype(int)
    else:
        y_test_arr = np.asarray(y_test).astype(int)

    n_samples = len(X_test)
    rows: List[Dict[str, Any]] = []

    for name, model in models_dict.items():
        # 1. Warmup
        warmup_n = min(warmup_samples, n_samples)
        _ = extract_model_probabilities(model, X_test[:warmup_n])

        # 2. Latency measurement over full test batch
        t0 = time.perf_counter()
        y_prob = extract_model_probabilities(model, X_test)
        elapsed_sec = time.perf_counter() - t0
        latency_ms_per_1k = (elapsed_sec / n_samples) * 1000.0 * 1000.0

        # 3. Primary metrics
        pr_auc = float(average_precision_score(y_test_arr, y_prob))
        try:
            roc_auc = float(roc_auc_score(y_test_arr, y_prob))
        except ValueError:
            roc_auc = 0.5

        # 4. Default threshold (0.50) evaluation
        preds_05 = (y_prob >= 0.50).astype(int)
        prec_05 = float(precision_score(y_test_arr, preds_05, zero_division=0))
        rec_05 = float(recall_score(y_test_arr, preds_05, zero_division=0))
        f1_05 = float(f1_score(y_test_arr, preds_05, zero_division=0))
        loss_05 = calculate_business_loss(y_test_arr, y_prob, threshold=0.50, c_fn=c_fn, c_fp=c_fp)

        # 5. Optimal threshold calibration (minimizing business loss)
        opt_tau, min_loss, _ = find_optimal_threshold(
            y_test_arr, y_prob, c_fn=c_fn, c_fp=c_fp, num_thresholds=num_thresholds
        )
        preds_opt = (y_prob >= opt_tau).astype(int)
        prec_opt = float(precision_score(y_test_arr, preds_opt, zero_division=0))
        rec_opt = float(recall_score(y_test_arr, preds_opt, zero_division=0))
        f1_opt = float(f1_score(y_test_arr, preds_opt, zero_division=0))

        rows.append({
            "Model": name,
            "PR-AUC": round(pr_auc, 5),
            "ROC-AUC": round(roc_auc, 5),
            "F1": round(f1_05, 5),
            "Business Loss": float(loss_05),
            "Precision": round(prec_05, 5),
            "Recall": round(rec_05, 5),
            "Optimal Threshold": round(opt_tau, 4),
            "F1 (Optimal)": round(f1_opt, 5),
            "Business Loss (Optimal)": float(min_loss),
            "Precision (Optimal)": round(prec_opt, 5),
            "Recall (Optimal)": round(rec_opt, 5),
            "Latency (ms/1000)": round(latency_ms_per_1k, 3),
        })

    df = pd.DataFrame(rows)
    return df
