"""Data Ingestion, Preprocessing, Scaling, and Stratified Splitting Pipeline.

Milestone 1 module for the Deep Learning Fraud Detection Engine.
Handles raw transaction data ingestion, schema validation, 70/15/15 stratified
splitting, robust anti-leakage scaling, class imbalance weight calculation,
and PyTorch DataLoader generation.
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
import pandas as pd
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import RobustScaler
import torch
from torch.utils.data import DataLoader, TensorDataset

# Canonical list of expected columns in European credit card dataset
PCA_FEATURE_NAMES: List[str] = [f"V{i}" for i in range(1, 29)]
RAW_FEATURE_NAMES: List[str] = ["Time"] + PCA_FEATURE_NAMES + ["Amount"]
EXPECTED_COLUMNS: List[str] = RAW_FEATURE_NAMES + ["Class"]
NUM_FEATURES: int = 30  # Time, V1..V28, Amount


def load_raw_data(csv_path: Union[str, Path]) -> pd.DataFrame:
    """Ingest and validate raw credit card transaction data.

    Performs schema validation, checks for complete absence of null/NaN values,
    and ensures the target label column contains strictly binary values {0, 1}.

    Args:
        csv_path: Path to credit card CSV file.

    Returns:
        Validated pandas DataFrame with 31 columns.

    Raises:
        FileNotFoundError: If csv_path does not exist on disk.
        ValueError: If required columns are missing, data contains NaNs,
            or the target label contains invalid non-binary values.
    """
    path = Path(csv_path)
    if not path.exists():
        raise FileNotFoundError(f"Dataset file not found at: {csv_path}")

    df = pd.read_csv(path)

    # 1. Column presence and ordering validation
    missing_cols = [c for c in EXPECTED_COLUMNS if c not in df.columns]
    if missing_cols:
        raise ValueError(f"Dataset is missing required columns: {missing_cols}")

    # 2. NaN / Null completeness check
    null_counts = df.isnull().sum()
    total_nulls = int(null_counts.sum())
    if total_nulls > 0:
        cols_with_nulls = null_counts[null_counts > 0].to_dict()
        raise ValueError(
            f"Dataset integrity check failed: found {total_nulls} missing/NaN values: {cols_with_nulls}"
        )

    # 3. Target label binary check
    unique_classes = set(df["Class"].dropna().unique())
    if not unique_classes.issubset({0, 1}):
        raise ValueError(
            f"Expected binary labels {{0, 1}} in 'Class' column, but found: {unique_classes}"
        )

    return df


def stratified_split_data(
    df: pd.DataFrame,
    random_state: int = 42,
    test_size: float = 0.30,
    val_ratio_of_temp: float = 0.50,
) -> Tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Perform exact 70/15/15 stratified train/val/test split preserving fraud ratio.

    Stage 1: 70% Train, 30% Temp (Val + Test) stratified by Class.
    Stage 2: Split 30% Temp into 50/50 -> 15% Val and 15% Test stratified by Class.

    For the 284,807-row credit card dataset with random_state=42:
      - Train (70%): 199,364 rows (199,020 legitimate, 344 fraud; 0.1725%)
      - Val   (15%): 42,721 rows (42,647 legitimate, 74 fraud; 0.1732%)
      - Test  (15%): 42,722 rows (42,648 legitimate, 74 fraud; 0.1732%)

    Args:
        df: Input raw DataFrame with 'Class' column.
        random_state: Fixed random seed for deterministic reproducibility.
        test_size: Proportion of dataset allocated to validation + test. Default 0.30.
        val_ratio_of_temp: Proportion of temp set allocated to validation. Default 0.50.

    Returns:
        Tuple of (train_df, val_df, test_df) with reset indices.

    Raises:
        ValueError: If 'Class' column is not found in df.
    """
    if "Class" not in df.columns:
        raise ValueError("DataFrame must contain 'Class' column for stratified splitting.")

    # Stage 1: Split into 70% train and 30% temp
    train_df, temp_df = train_test_split(
        df,
        test_size=test_size,
        random_state=random_state,
        stratify=df["Class"],
    )

    # Stage 2: Split 30% temp equally into 15% validation and 15% test
    val_df, test_df = train_test_split(
        temp_df,
        test_size=val_ratio_of_temp,
        random_state=random_state,
        stratify=temp_df["Class"],
    )

    # Clean indices
    train_df = train_df.reset_index(drop=True)
    val_df = val_df.reset_index(drop=True)
    test_df = test_df.reset_index(drop=True)

    return train_df, val_df, test_df


def scale_features(
    train_df: pd.DataFrame,
    val_df: pd.DataFrame,
    test_df: pd.DataFrame,
    use_log1p_amount: bool = False,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, Any],
]:
    """Scale non-PCA features (Time and Amount) with strict anti-leakage guarantee.

    Fits RobustScaler ONLY on the training split (`train_df`), then transforms
    train, validation, and test splits using the training-fitted parameters.
    PCA features (`V1`..`V28`) remain unscaled to preserve their orthogonal PCA geometry.

    The final 30-feature matrix order conforms strictly to:
      `[Time_scaled, V1, V2, ..., V28, Amount_scaled]`

    Args:
        train_df: Training DataFrame.
        val_df: Validation DataFrame.
        test_df: Test DataFrame.
        use_log1p_amount: If True, applies log1p transform before RobustScaler on Amount.
            Useful for extreme positive skewness suppression. Default False.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test, scaler_dict):
          - X_*: np.ndarray of shape (N, 30) with dtype np.float32.
          - y_*: np.ndarray of shape (N,) with dtype np.int64.
          - scaler_dict: dictionary with fitted scalers and metadata.
    """
    # Extract labels
    y_train = train_df["Class"].to_numpy(dtype=np.int64)
    y_val = val_df["Class"].to_numpy(dtype=np.int64)
    y_test = test_df["Class"].to_numpy(dtype=np.int64)

    # 1. Scale Time via RobustScaler fitted strictly on train_df
    time_scaler = RobustScaler()
    time_train = train_df[["Time"]].to_numpy(dtype=np.float64)
    time_val = val_df[["Time"]].to_numpy(dtype=np.float64)
    time_test = test_df[["Time"]].to_numpy(dtype=np.float64)

    time_train_scaled = time_scaler.fit_transform(time_train)
    time_val_scaled = time_scaler.transform(time_val)
    time_test_scaled = time_scaler.transform(time_test)

    # 2. Scale Amount (optionally log1p first) via RobustScaler fitted strictly on train_df
    amount_scaler = RobustScaler()
    amt_train = train_df[["Amount"]].to_numpy(dtype=np.float64)
    amt_val = val_df[["Amount"]].to_numpy(dtype=np.float64)
    amt_test = test_df[["Amount"]].to_numpy(dtype=np.float64)

    if use_log1p_amount:
        amt_train = np.log1p(np.maximum(amt_train, 0.0))
        amt_val = np.log1p(np.maximum(amt_val, 0.0))
        amt_test = np.log1p(np.maximum(amt_test, 0.0))

    amt_train_scaled = amount_scaler.fit_transform(amt_train)
    amt_val_scaled = amount_scaler.transform(amt_val)
    amt_test_scaled = amount_scaler.transform(amt_test)

    # 3. Extract PCA features V1..V28
    pca_train = train_df[PCA_FEATURE_NAMES].to_numpy(dtype=np.float64)
    pca_val = val_df[PCA_FEATURE_NAMES].to_numpy(dtype=np.float64)
    pca_test = test_df[PCA_FEATURE_NAMES].to_numpy(dtype=np.float64)

    # 4. Assemble 30-feature matrices: [Time_scaled, V1..V28, Amount_scaled]
    X_train = np.hstack([time_train_scaled, pca_train, amt_train_scaled]).astype(np.float32)
    X_val = np.hstack([time_val_scaled, pca_val, amt_val_scaled]).astype(np.float32)
    X_test = np.hstack([time_test_scaled, pca_test, amt_test_scaled]).astype(np.float32)

    feature_names = ["Time"] + PCA_FEATURE_NAMES + ["Amount"]

    scaler_dict: Dict[str, Any] = {
        "time_scaler": time_scaler,
        "amount_scaler": amount_scaler,
        "use_log1p_amount": use_log1p_amount,
        "feature_names": feature_names,
        "num_features": NUM_FEATURES,
        "time_center": float(time_scaler.center_[0]),
        "time_scale": float(time_scaler.scale_[0]),
        "amount_center": float(amount_scaler.center_[0]),
        "amount_scale": float(amount_scaler.scale_[0]),
    }

    return X_train, X_val, X_test, y_train, y_val, y_test, scaler_dict


def transform_new_data(
    df: pd.DataFrame,
    scaler_dict: Dict[str, Any],
) -> np.ndarray:
    """Transform incoming new transaction DataFrame using fitted scaler parameters.

    Converts raw transactions with schema ['Time', 'V1'..'V28', 'Amount']
    into the canonical scaled 30-feature float32 matrix.

    Args:
        df: New transaction DataFrame with raw features.
        scaler_dict: Dictionary returned by scale_features.

    Returns:
        np.ndarray of shape (N, 30) with dtype np.float32.
    """
    time_scaler: RobustScaler = scaler_dict["time_scaler"]
    amount_scaler: RobustScaler = scaler_dict["amount_scaler"]
    use_log1p_amount: bool = scaler_dict.get("use_log1p_amount", False)

    time_raw = df[["Time"]].to_numpy(dtype=np.float64)
    time_scaled = time_scaler.transform(time_raw)

    amt_raw = df[["Amount"]].to_numpy(dtype=np.float64)
    if use_log1p_amount:
        amt_raw = np.log1p(np.maximum(amt_raw, 0.0))
    amt_scaled = amount_scaler.transform(amt_raw)

    pca_features = df[PCA_FEATURE_NAMES].to_numpy(dtype=np.float64)

    X_new = np.hstack([time_scaled, pca_features, amt_scaled]).astype(np.float32)
    return X_new


def load_and_preprocess_data(
    csv_path: Union[str, Path],
    random_state: int = 42,
    use_log1p_amount: bool = False,
) -> Tuple[
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    np.ndarray,
    Dict[str, Any],
]:
    """End-to-end data pipeline: load, validate, stratified split, and robustly scale.

    High-level entry point conforming to PROJECT.md interface contracts.

    Args:
        csv_path: Path to creditcard_1.csv.
        random_state: Deterministic random seed (default 42).
        use_log1p_amount: Whether to apply log1p before scaling Amount.

    Returns:
        Tuple of (X_train, X_val, X_test, y_train, y_val, y_test, scaler_dict).
    """
    df = load_raw_data(csv_path)
    train_df, val_df, test_df = stratified_split_data(df, random_state=random_state)
    return scale_features(train_df, val_df, test_df, use_log1p_amount=use_log1p_amount)


def get_dataloaders(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    batch_size: int = 1024,
    shuffle_train: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
    target_as_2d: bool = True,
) -> Tuple[DataLoader, DataLoader, DataLoader]:
    """Create PyTorch DataLoaders for train, validation, and test splits.

    Converts feature matrices and label vectors to PyTorch float32 tensors.
    Training DataLoader enables shuffling by default; validation and test loaders
    are sequential (shuffle=False).

    Args:
        X_train: Training features, shape (N_train, 30).
        y_train: Training labels, shape (N_train,).
        X_val: Validation features, shape (N_val, 30).
        y_val: Validation labels, shape (N_val,).
        X_test: Test features, shape (N_test, 30).
        y_test: Test labels, shape (N_test,).
        batch_size: Mini-batch size. Default 1024.
        shuffle_train: Whether to shuffle training batches. Default True.
        num_workers: PyTorch DataLoader subprocesses. Default 0 (single process).
        pin_memory: Whether to pin memory for GPU transfers. Default False.
        target_as_2d: If True, targets are shaped (batch_size, 1) for BCEWithLogitsLoss.
            If False, targets are shaped (batch_size,). Default True.

    Returns:
        Tuple of (train_loader, val_loader, test_loader).
    """
    X_tr_t = torch.tensor(X_train, dtype=torch.float32)
    X_va_t = torch.tensor(X_val, dtype=torch.float32)
    X_te_t = torch.tensor(X_test, dtype=torch.float32)

    if target_as_2d:
        y_tr_t = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        y_va_t = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
        y_te_t = torch.tensor(y_test, dtype=torch.float32).view(-1, 1)
    else:
        y_tr_t = torch.tensor(y_train, dtype=torch.float32).view(-1)
        y_va_t = torch.tensor(y_val, dtype=torch.float32).view(-1)
        y_te_t = torch.tensor(y_test, dtype=torch.float32).view(-1)

    train_ds = TensorDataset(X_tr_t, y_tr_t)
    val_ds = TensorDataset(X_va_t, y_va_t)
    test_ds = TensorDataset(X_te_t, y_te_t)

    train_loader = DataLoader(
        train_ds,
        batch_size=batch_size,
        shuffle=shuffle_train,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    val_loader = DataLoader(
        val_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    test_loader = DataLoader(
        test_ds,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )

    return train_loader, val_loader, test_loader


def get_autoencoder_dataloader(
    X_train: np.ndarray,
    y_train: np.ndarray,
    batch_size: int = 1024,
    shuffle: bool = True,
    num_workers: int = 0,
    pin_memory: bool = False,
) -> DataLoader:
    """Create PyTorch DataLoader for Anomaly Autoencoder trained exclusively on legitimate records.

    Filters X_train for Class == 0 only (exactly 199,020 legitimate samples).
    Pairs each input X with reconstruction target equal to itself (X, X).

    Args:
        X_train: Training features, shape (N_train, 30).
        y_train: Training labels, shape (N_train,).
        batch_size: Mini-batch size. Default 1024.
        shuffle: Whether to shuffle training batches. Default True.
        num_workers: PyTorch DataLoader subprocesses. Default 0.
        pin_memory: Whether to pin memory. Default False.

    Returns:
        PyTorch DataLoader yielding (X_batch, X_batch) tuples of shape (batch, 30).

    Raises:
        ValueError: If no legitimate samples (y == 0) are found in y_train.
    """
    legit_mask = y_train.ravel() == 0
    num_legit = int(np.sum(legit_mask))
    if num_legit == 0:
        raise ValueError("Cannot construct autoencoder dataloader: zero legitimate transactions found.")

    X_legit = X_train[legit_mask]
    X_tensor = torch.tensor(X_legit, dtype=torch.float32)

    # TensorDataset with (X, X) for reconstruction loss
    ae_dataset = TensorDataset(X_tensor, X_tensor)

    ae_loader = DataLoader(
        ae_dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
    )
    return ae_loader


def compute_imbalance_weights(
    y_train: np.ndarray,
    as_tensor: bool = False,
) -> Union[float, torch.Tensor]:
    """Compute positive class weight (pos_weight) for PyTorch BCEWithLogitsLoss.

    Formula:
        pos_weight = N_negative / N_positive = 199,020 / 344 = 578.5465

    Args:
        y_train: Training labels array.
        as_tensor: If True, returns torch.FloatTensor([pos_weight]).
            If False, returns float. Default False.

    Returns:
        Scalar float or torch.FloatTensor of positive class weight.

    Raises:
        ValueError: If positive class count is zero.
    """
    labels = y_train.ravel()
    n_neg = int(np.sum(labels == 0))
    n_pos = int(np.sum(labels == 1))

    if n_pos == 0:
        raise ValueError("Cannot compute imbalance weight: positive class count is zero.")

    pos_weight = float(n_neg / n_pos)

    if as_tensor:
        return torch.tensor([pos_weight], dtype=torch.float32)
    return pos_weight


def compute_class_weights(y_train: np.ndarray) -> Dict[int, float]:
    """Compute balanced class weights for scikit-learn or GBDT models.

    Formula:
        weight_c = N_total / (2 * N_c)
        Class 0: 199,364 / (2 * 199,020) = 0.500864
        Class 1: 199,364 / (2 * 344) = 289.773256

    Args:
        y_train: Training labels array.

    Returns:
        Dictionary mapping class {0: weight_0, 1: weight_1}.
    """
    labels = y_train.ravel()
    n_total = len(labels)
    n_neg = int(np.sum(labels == 0))
    n_pos = int(np.sum(labels == 1))

    if n_neg == 0 or n_pos == 0:
        raise ValueError("Cannot compute class weights: one or more classes have zero samples.")

    w0 = float(n_total / (2.0 * n_neg))
    w1 = float(n_total / (2.0 * n_pos))
    return {0: w0, 1: w1}
