"""Deep Learning Model Architectures and Focal Loss for Fraud Detection.

Milestone 2 module for the Deep Learning Fraud Detection Engine.
Provides:
  - ResidualBlock: Tabular residual block with skip connections, BatchNorm1d,
    LeakyReLU, and Dropout.
  - ResidualMLP (and DeepResidualMLP): 3-block Tabular ResNet with prior logit bias
    initialization (b0 ~ -6.361) to prevent early gradient divergence.
  - BinaryFocalLoss (and FocalLoss, BinaryFocalLossWithLogits): Numerically stable
    focal loss operating on raw logits with extreme numerical resilience.
  - AnomalyAutoencoder: 7-layer symmetrical bottleneck autoencoder
    (30 -> 16 -> 8 -> 4 -> 8 -> 16 -> 30) for unsupervised anomaly detection.
  - Training loops: train_residual_mlp and train_autoencoder with AdamW, gradient
    clipping, early stopping, and checkpoint management.
"""

from __future__ import annotations

import copy
import math
import os
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple, Union

import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, TensorDataset

# Default project paths
PROJECT_ROOT = Path(__file__).resolve().parent.parent
DEFAULT_MODELS_DIR = PROJECT_ROOT / "models"


def set_seed(seed: int = 42) -> None:
    """Enforce deterministic reproducibility across Python, NumPy, and PyTorch CPU/GPU.

    Args:
        seed: Integer random seed (default 42).
    """
    import random

    random.seed(seed)
    os.environ["PYTHONHASHSEED"] = str(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed(seed)
        torch.cuda.manual_seed_all(seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False


class ResidualBlock(nn.Module):
    """Tabular Residual Block with skip connection.

    Architecture:
      Main path F(x):
        Linear(in_features, out_features) -> BatchNorm1d -> LeakyReLU(negative_slope)
        -> Dropout(dropout) -> Linear(out_features, out_features) -> BatchNorm1d
      Shortcut path:
        Identity if in_features == out_features
        Linear(in_features, out_features) if in_features != out_features
      Output:
        LeakyReLU(shortcut(x) + F(x))

    Args:
        in_features: Input feature dimension.
        out_features: Output feature dimension.
        dropout: Dropout probability. Default 0.2.
        negative_slope: LeakyReLU negative slope. Default 0.1.
    """

    def __init__(
        self,
        in_features: int,
        out_features: int,
        dropout: float = 0.2,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        self.in_features = in_features
        self.out_features = out_features
        self.dropout = dropout
        self.negative_slope = negative_slope

        self.fc1 = nn.Linear(in_features, out_features)
        self.bn1 = nn.BatchNorm1d(out_features)
        self.act1 = nn.LeakyReLU(negative_slope)
        self.drop = nn.Dropout(dropout)

        self.fc2 = nn.Linear(out_features, out_features)
        self.bn2 = nn.BatchNorm1d(out_features)

        if in_features != out_features:
            self.shortcut = nn.Sequential(
                nn.Linear(in_features, out_features),
                nn.BatchNorm1d(out_features),
            )
        else:
            self.shortcut = nn.Identity()

        self.act_out = nn.LeakyReLU(negative_slope)

        # Kaiming He initialization
        nn.init.kaiming_normal_(self.fc1.weight, a=negative_slope, nonlinearity="leaky_relu")
        nn.init.zeros_(self.fc1.bias)
        nn.init.kaiming_normal_(self.fc2.weight, a=negative_slope, nonlinearity="leaky_relu")
        nn.init.zeros_(self.fc2.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass through residual block.

        Args:
            x: Input tensor of shape (batch_size, in_features).

        Returns:
            Output tensor of shape (batch_size, out_features).
        """
        residual = self.shortcut(x)
        out = self.fc1(x)
        out = self.bn1(out)
        out = self.act1(out)
        out = self.drop(out)
        out = self.fc2(out)
        out = self.bn2(out)
        return self.act_out(residual + out)


class ResidualMLP(nn.Module):
    """3-Block Tabular ResNet for Credit Card Fraud Detection.

    Designed for 30 input features (Time, V1..V28, Amount). Features:
      - Input projection stem (30 -> 128) with BatchNorm1d, LeakyReLU, Dropout.
      - 3 Residual stages with hidden dimensions [128, 64, 32].
      - Linear classification head producing scalar raw logit (batch_size, 1).
      - Prior logit bias initialization: b0 = log(pi / (1 - pi)) approx -6.361,
        where pi = 344 / 199364 = 0.0017254. Eliminates early gradient divergence.
      - predict_proba method for seamless evaluation and scikit-learn compatibility.

    Args:
        input_dim: Input feature count. Default 30.
        hidden_dims: Tuple of hidden dimensions. Default (128, 64, 32).
        dropout: Dropout rate. Default 0.2.
        negative_slope: LeakyReLU negative slope. Default 0.1.
        prior_prob: Prior positive probability for logit bias. Default 0.0017254.
    """

    def __init__(
        self,
        input_dim: int = 30,
        hidden_dims: Tuple[int, int, int] = (128, 64, 32),
        dropout: float = 0.2,
        negative_slope: float = 0.1,
        prior_prob: float = 0.0017254,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.hidden_dims = hidden_dims
        self.dropout = dropout
        self.negative_slope = negative_slope
        self.prior_prob = prior_prob

        h0, h1, h2 = hidden_dims

        # 1. Input Stem
        self.input_layer = nn.Sequential(
            nn.Linear(input_dim, h0),
            nn.BatchNorm1d(h0),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(dropout),
        )

        # 2. Residual Block 1: h0 -> h0
        self.block1 = nn.Sequential(
            nn.Linear(h0, h0),
            nn.BatchNorm1d(h0),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(dropout),
            nn.Linear(h0, h0),
            nn.BatchNorm1d(h0),
        )

        # Downsample projection 1: h0 -> h1
        self.downsample1 = nn.Sequential(
            nn.Linear(h0, h1),
            nn.BatchNorm1d(h1),
        )

        # 3. Residual Block 2: h1 -> h1
        self.block2 = nn.Sequential(
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(dropout),
            nn.Linear(h1, h1),
            nn.BatchNorm1d(h1),
        )

        # Downsample projection 2: h1 -> h2
        self.downsample2 = nn.Sequential(
            nn.Linear(h1, h2),
            nn.BatchNorm1d(h2),
        )

        # 4. Residual Block 3: h2 -> h2
        self.block3 = nn.Sequential(
            nn.Linear(h2, h2),
            nn.BatchNorm1d(h2),
            nn.LeakyReLU(negative_slope),
            nn.Dropout(dropout),
            nn.Linear(h2, h2),
            nn.BatchNorm1d(h2),
        )

        # 5. Output Head: h2 -> 1 raw logit
        self.head = nn.Linear(h2, 1)
        self.act = nn.LeakyReLU(negative_slope)

        # Weight initialization
        self._init_weights()

        # Prior logit bias initialization: log(pi / (1 - pi))
        if prior_prob is not None and 0.0 < prior_prob < 1.0:
            b0 = math.log(prior_prob / (1.0 - prior_prob))
            nn.init.constant_(self.head.bias, b0)

    def _init_weights(self) -> None:
        """Apply Kaiming normal initialization to linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, a=self.negative_slope, nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Forward pass returning raw unactivated logits of shape (batch_size, 1).

        Args:
            x: Input tensor of shape (batch_size, input_dim).

        Returns:
            Scalar logits of shape (batch_size, 1).
        """
        out = self.input_layer(x)
        out = self.act(out + self.block1(out))
        res1 = self.downsample1(out)
        out = self.act(res1 + self.block2(res1))
        res2 = self.downsample2(out)
        out = self.act(res2 + self.block3(res2))
        logits = self.head(out)
        return logits

    def predict_proba(
        self, X: Union[np.ndarray, torch.Tensor]
    ) -> np.ndarray:
        """Compute predicted fraud probabilities via sigmoid(logits).

        Operates safely in eval mode with no_grad.

        Args:
            X: Input array or tensor of shape (N, 30).

        Returns:
            1D NumPy array of probabilities of shape (N,).
        """
        self.eval()
        with torch.no_grad():
            if isinstance(X, np.ndarray):
                t = torch.from_numpy(X.astype(np.float32))
            else:
                t = torch.as_tensor(X, dtype=torch.float32)

            device = next(self.parameters()).device
            t = t.to(device)
            logits = self.forward(t)
            probs = torch.sigmoid(logits).cpu().numpy().flatten()
        return probs


# Aliases for architectural flexibility and project compatibility
DeepResidualMLP = ResidualMLP


class BinaryFocalLoss(nn.Module):
    """Numerically Stable Binary Focal Loss operating directly on raw logits.

    Mathematical Formulation:
      bce = BCEWithLogitsLoss(z, y, reduction='none')
      p_t = exp(-bce)
      alpha_t = alpha * y + (1 - alpha) * (1 - y)
      FL(z, y) = alpha_t * (1 - p_t)^gamma * bce

    By leveraging PyTorch's log-sum-exp stabilization inside BCEWithLogitsLoss,
    this formulation evaluates cleanly across extreme logits z in [-500, +500]
    without NaN or Inf overflow, while suppressing well-classified negatives
    by over 10^4x to 10^11x.

    Args:
        alpha: Positive class weight scalar (0 < alpha < 1). Default 0.25.
        gamma: Focusing parameter dampening easy examples (gamma >= 0). Default 2.0.
        reduction: Loss reduction: 'mean', 'sum', or 'none'. Default 'mean'.
    """

    def __init__(
        self,
        alpha: float = 0.25,
        gamma: float = 2.0,
        reduction: str = "mean",
    ):
        super().__init__()
        self.alpha = float(alpha)
        self.gamma = float(gamma)
        self.reduction = reduction.lower()

        if self.reduction not in ("mean", "sum", "none"):
            raise ValueError(
                f"Unsupported reduction '{reduction}'. Expected 'mean', 'sum', or 'none'."
            )

    def forward(
        self, logits: torch.Tensor, targets: torch.Tensor
    ) -> torch.Tensor:
        """Compute Binary Focal Loss.

        Args:
            logits: Predicted raw logits of shape (N, ...) or (N, 1).
            targets: Binary ground truth labels {0, 1} matching logits shape or 1D.

        Returns:
            Scalar tensor (if reduction is 'mean' or 'sum') or tensor of elementwise losses.
        """
        # Align targets shape with logits
        if targets.shape != logits.shape:
            targets = targets.view_as(logits)

        targets_f = targets.float()

        # 1. Numerically stable BCE with logits (uses log-sum-exp)
        bce_loss = F.binary_cross_entropy_with_logits(
            logits, targets_f, reduction="none"
        )

        # 2. Derive p_t = exp(-bce_loss)
        p_t = torch.exp(-bce_loss)

        # 3. Modulating factor (1 - p_t)^gamma
        modulating_factor = (1.0 - p_t) ** self.gamma

        # 4. Class-balancing alpha_t: alpha for y=1, (1 - alpha) for y=0
        alpha_t = targets_f * self.alpha + (1.0 - targets_f) * (1.0 - self.alpha)

        # 5. Modulated focal loss
        focal_loss = alpha_t * modulating_factor * bce_loss

        if self.reduction == "mean":
            return focal_loss.mean()
        elif self.reduction == "sum":
            return focal_loss.sum()
        return focal_loss


# Universal aliases
FocalLoss = BinaryFocalLoss
BinaryFocalLossWithLogits = BinaryFocalLoss


class AnomalyAutoencoder(nn.Module):
    """Symmetrical Bottleneck Autoencoder for Unsupervised Anomaly Detection.

    Topology: 30 -> 16 -> 8 -> 4 -> 8 -> 16 -> 30
      - Encoder: Linear -> BatchNorm1d -> LeakyReLU(0.1) compressing to 4D latent.
      - Decoder: Linear -> BatchNorm1d -> LeakyReLU(0.1) reconstructing 30D input.
      - Anomaly score: Per-sample Mean Squared Error (MSE) across the 30 features:
          s(x) = (1 / 30) * sum_{j=1}^30 (x_j - x_hat_j)^2
      - Trained exclusively on legitimate transactions (y = 0).

    Args:
        input_dim: Input feature dimension. Default 30.
        negative_slope: LeakyReLU negative slope. Default 0.1.
    """

    def __init__(
        self,
        input_dim: int = 30,
        negative_slope: float = 0.1,
    ):
        super().__init__()
        self.input_dim = input_dim
        self.negative_slope = negative_slope

        # Encoder: 30 -> 16 -> 8 -> 4
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(negative_slope),
            nn.Linear(16, 8),
            nn.BatchNorm1d(8),
            nn.LeakyReLU(negative_slope),
            nn.Linear(8, 4),
            nn.BatchNorm1d(4),
            nn.LeakyReLU(negative_slope),
        )

        # Decoder: 4 -> 8 -> 16 -> 30
        self.decoder = nn.Sequential(
            nn.Linear(4, 8),
            nn.BatchNorm1d(8),
            nn.LeakyReLU(negative_slope),
            nn.Linear(8, 16),
            nn.BatchNorm1d(16),
            nn.LeakyReLU(negative_slope),
            nn.Linear(16, input_dim),
        )

        # Anomaly scoring calibration parameters
        self.threshold_: Optional[float] = None
        self.scale_: Optional[float] = None

        self._init_weights()

    def _init_weights(self) -> None:
        """Apply Kaiming normal initialization to linear layers."""
        for m in self.modules():
            if isinstance(m, nn.Linear):
                nn.init.kaiming_normal_(
                    m.weight, a=self.negative_slope, nonlinearity="leaky_relu"
                )
                if m.bias is not None:
                    nn.init.zeros_(m.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Reconstruct 30D input vector through encoder-decoder bottleneck.

        Args:
            x: Input tensor of shape (batch_size, 30).

        Returns:
            Reconstructed tensor of shape (batch_size, 30).
        """
        encoded = self.encoder(x)
        decoded = self.decoder(encoded)
        return decoded

    def compute_anomaly_score(
        self, x: Union[np.ndarray, torch.Tensor]
    ) -> torch.Tensor:
        """Calculate per-sample Mean Squared Error (MSE) reconstruction error.

        Operates in eval mode with no_grad. Returns a 1D tensor of shape (batch_size,).

        Args:
            x: Input features, shape (N, 30).

        Returns:
            1D torch.Tensor of per-sample MSE scores of shape (N,).
        """
        self.eval()
        with torch.no_grad():
            if isinstance(x, np.ndarray):
                t = torch.from_numpy(x.astype(np.float32))
            else:
                t = torch.as_tensor(x, dtype=torch.float32)

            device = next(self.parameters()).device
            t = t.to(device)
            reconstructed = self.forward(t)
            mse = torch.mean((t - reconstructed) ** 2, dim=1)
        return mse

    def predict_proba(
        self, X: Union[np.ndarray, torch.Tensor]
    ) -> np.ndarray:
        """Map continuous anomaly scores to normalized [0, 1] range for benchmark comparison.

        If calibrated threshold_ and scale_ exist, uses sigmoid mapping:
          p = 1 / (1 + exp(-(score - threshold) / scale))
        Otherwise applies batch min-max normalization.

        Args:
            X: Input features, shape (N, 30).

        Returns:
            1D NumPy array of anomaly probabilities in [0, 1].
        """
        scores = self.compute_anomaly_score(X)
        if isinstance(scores, torch.Tensor):
            scores_np = scores.cpu().numpy()
        else:
            scores_np = np.asarray(scores)

        if self.threshold_ is not None and self.scale_ is not None:
            scale = max(float(self.scale_), 1e-6)
            probs = 1.0 / (1.0 + np.exp(-(scores_np - self.threshold_) / scale))
        else:
            s_min = float(np.min(scores_np))
            s_max = float(np.max(scores_np))
            if s_max > s_min:
                probs = (scores_np - s_min) / (s_max - s_min)
            else:
                probs = np.zeros_like(scores_np)

        return np.clip(probs, 0.0, 1.0)


# ==============================================================================
# Model Training Routines
# ==============================================================================


def train_residual_mlp(
    model: Optional[ResidualMLP] = None,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    num_epochs: int = 20,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-4,
    gamma: float = 2.0,
    alpha: float = 0.25,
    patience: int = 5,
    max_grad_norm: float = 1.0,
    device: Union[str, torch.device] = "cpu",
    checkpoint_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Tuple[ResidualMLP, Dict[str, List[float]]]:
    """Train Deep Residual MLP with Binary Focal Loss, AdamW, and early stopping.

    Monitors validation PR-AUC (Average Precision) at the end of each epoch and
    restores the best checkpoint state to guarantee peak generalization.

    Args:
        model: Existing ResidualMLP instance or None to instantiate.
        train_loader: PyTorch DataLoader for training.
        val_loader: PyTorch DataLoader for validation.
        X_train: Alternative NumPy array of training features (N, 30).
        y_train: Alternative NumPy array of training labels (N,).
        X_val: Alternative NumPy array of validation features (N_val, 30).
        y_val: Alternative NumPy array of validation labels (N_val,).
        num_epochs: Maximum epochs. Default 20.
        batch_size: Mini-batch size if building DataLoaders. Default 1024.
        learning_rate: AdamW learning rate. Default 1e-3.
        weight_decay: AdamW weight decay. Default 1e-4.
        gamma: Focal Loss focusing parameter. Default 2.0.
        alpha: Focal Loss alpha parameter. Default 0.25.
        patience: Early stopping patience epochs on val PR-AUC. Default 5.
        max_grad_norm: Maximum gradient norm for clipping. Default 1.0.
        device: Torch device ('cpu' or 'cuda').
        checkpoint_path: Path to save best model checkpoint. Default models/residual_mlp_best.pt.
        verbose: If True, prints epoch progress and metrics.

    Returns:
        Tuple of (best_model, history_dict).
    """
    dev = torch.device(device)

    # 1. Build DataLoaders from arrays if not provided
    if train_loader is None:
        if X_train is None or y_train is None:
            raise ValueError("Either train_loader or (X_train, y_train) must be provided.")
        tx = torch.tensor(X_train, dtype=torch.float32)
        ty = torch.tensor(y_train, dtype=torch.float32).view(-1, 1)
        train_loader = DataLoader(TensorDataset(tx, ty), batch_size=batch_size, shuffle=True)

    if val_loader is None and X_val is not None and y_val is not None:
        vx = torch.tensor(X_val, dtype=torch.float32)
        vy = torch.tensor(y_val, dtype=torch.float32).view(-1, 1)
        val_loader = DataLoader(TensorDataset(vx, vy), batch_size=batch_size, shuffle=False)

    # 2. Instantiate model if needed
    if model is None:
        model = ResidualMLP(input_dim=30)
    model.to(dev)

    criterion = BinaryFocalLoss(alpha=alpha, gamma=gamma, reduction="mean")
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # 3. Checkpoint setup
    if checkpoint_path is None:
        DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_path = DEFAULT_MODELS_DIR / "residual_mlp_best.pt"
    else:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
        "val_pr_auc": [],
        "val_roc_auc": [],
    }

    best_val_pr_auc = -1.0
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, num_epochs + 1):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        train_batches = 0

        for bx, by in train_loader:
            bx = bx.to(dev)
            by = by.to(dev)

            optimizer.zero_grad()
            logits = model(bx)
            loss = criterion(logits, by)

            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            running_train_loss += loss.item()
            train_batches += 1

        avg_train_loss = running_train_loss / max(train_batches, 1)
        history["train_loss"].append(avg_train_loss)

        # --- Validation Phase ---
        val_loss = 0.0
        val_pr_auc = 0.0
        val_roc_auc = 0.0

        if val_loader is not None:
            model.eval()
            running_val_loss = 0.0
            val_batches = 0
            all_preds: List[float] = []
            all_targets: List[int] = []

            with torch.no_grad():
                for vx, vy in val_loader:
                    vx = vx.to(dev)
                    vy = vy.to(dev)

                    logits = model(vx)
                    loss = criterion(logits, vy)
                    running_val_loss += loss.item()
                    val_batches += 1

                    probs = torch.sigmoid(logits).cpu().numpy().flatten()
                    targets = vy.cpu().numpy().flatten().astype(int)

                    all_preds.extend(probs.tolist())
                    all_targets.extend(targets.tolist())

            val_loss = running_val_loss / max(val_batches, 1)
            targets_arr = np.array(all_targets)
            preds_arr = np.array(all_preds)

            if len(np.unique(targets_arr)) > 1:
                val_pr_auc = float(average_precision_score(targets_arr, preds_arr))
                val_roc_auc = float(roc_auc_score(targets_arr, preds_arr))

            history["val_loss"].append(val_loss)
            history["val_pr_auc"].append(val_pr_auc)
            history["val_roc_auc"].append(val_roc_auc)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{num_epochs:02d} | "
                    f"Train Loss: {avg_train_loss:.5f} | "
                    f"Val Loss: {val_loss:.5f} | "
                    f"Val PR-AUC: {val_pr_auc:.4f} | "
                    f"Val ROC-AUC: {val_roc_auc:.4f}"
                )

            # Checkpoint on best validation PR-AUC
            if val_pr_auc > best_val_pr_auc:
                best_val_pr_auc = val_pr_auc
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0

                # Save checkpoint to disk
                torch.save(best_state, checkpoint_path)
                # Also save to resnet_mlp_best.pt for full cross-compatibility
                alt_checkpoint = checkpoint_path.parent / "resnet_mlp_best.pt"
                if alt_checkpoint != checkpoint_path:
                    torch.save(best_state, alt_checkpoint)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print(
                            f"Early stopping triggered at epoch {epoch} "
                            f"(Best Val PR-AUC: {best_val_pr_auc:.4f})"
                        )
                    break
        else:
            if verbose:
                print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train Loss: {avg_train_loss:.5f}")

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    elif checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=dev))

    return model, history


def train_autoencoder(
    model: Optional[AnomalyAutoencoder] = None,
    train_loader: Optional[DataLoader] = None,
    val_loader: Optional[DataLoader] = None,
    X_train: Optional[np.ndarray] = None,
    y_train: Optional[np.ndarray] = None,
    X_val: Optional[np.ndarray] = None,
    y_val: Optional[np.ndarray] = None,
    num_epochs: int = 15,
    batch_size: int = 1024,
    learning_rate: float = 1e-3,
    weight_decay: float = 1e-5,
    patience: int = 5,
    max_grad_norm: float = 1.0,
    device: Union[str, torch.device] = "cpu",
    checkpoint_path: Optional[Union[str, Path]] = None,
    verbose: bool = True,
) -> Tuple[AnomalyAutoencoder, Dict[str, List[float]]]:
    """Train Unsupervised Anomaly Autoencoder exclusively on legitimate transactions.

    Minimizes Mean Squared Reconstruction Error on legitimate samples (y == 0).
    Monitors validation reconstruction MSE for early stopping. Calibrates anomaly
    threshold at the 99.0th percentile of legitimate training reconstruction errors.

    Args:
        model: Existing AnomalyAutoencoder instance or None to instantiate.
        train_loader: PyTorch DataLoader yielding (x, x) pairs.
        val_loader: PyTorch DataLoader for validation.
        X_train: Training features array.
        y_train: Training labels array (filtered for y == 0 if provided).
        X_val: Validation features array.
        y_val: Validation labels array.
        num_epochs: Maximum epochs. Default 15.
        batch_size: Mini-batch size. Default 1024.
        learning_rate: AdamW learning rate. Default 1e-3.
        weight_decay: AdamW weight decay. Default 1e-5.
        patience: Early stopping patience epochs. Default 5.
        max_grad_norm: Max gradient norm for clipping. Default 1.0.
        device: Device ('cpu' or 'cuda').
        checkpoint_path: Path to save checkpoint. Default models/autoencoder_best.pt.
        verbose: Verbose logging flag.

    Returns:
        Tuple of (best_model, history_dict).
    """
    dev = torch.device(device)

    # 1. Filter legitimate training data if raw arrays provided
    if train_loader is None:
        if X_train is None:
            raise ValueError("Either train_loader or X_train must be provided.")
        if y_train is not None:
            legit_mask = y_train.ravel() == 0
            X_legit = X_train[legit_mask]
        else:
            X_legit = X_train

        tx = torch.tensor(X_legit, dtype=torch.float32)
        train_loader = DataLoader(
            TensorDataset(tx, tx), batch_size=batch_size, shuffle=True
        )

    # Validation loader (legitimate records preferred for reconstruction baseline)
    if val_loader is None and X_val is not None:
        if y_val is not None:
            legit_val_mask = y_val.ravel() == 0
            X_val_legit = X_val[legit_val_mask]
        else:
            X_val_legit = X_val

        vx = torch.tensor(X_val_legit, dtype=torch.float32)
        val_loader = DataLoader(
            TensorDataset(vx, vx), batch_size=batch_size, shuffle=False
        )

    # 2. Instantiate model if needed
    if model is None:
        model = AnomalyAutoencoder(input_dim=30)
    model.to(dev)

    criterion = nn.MSELoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=learning_rate, weight_decay=weight_decay)

    # 3. Checkpoint setup
    if checkpoint_path is None:
        DEFAULT_MODELS_DIR.mkdir(parents=True, exist_ok=True)
        checkpoint_path = DEFAULT_MODELS_DIR / "autoencoder_best.pt"
    else:
        checkpoint_path = Path(checkpoint_path)
        checkpoint_path.parent.mkdir(parents=True, exist_ok=True)

    history: Dict[str, List[float]] = {
        "train_loss": [],
        "val_loss": [],
    }

    best_val_loss = float("inf")
    best_state = None
    epochs_no_improve = 0

    for epoch in range(1, num_epochs + 1):
        # --- Training Phase ---
        model.train()
        running_train_loss = 0.0
        train_batches = 0

        for bx, b_target in train_loader:
            bx = bx.to(dev)
            b_target = b_target.to(dev)

            optimizer.zero_grad()
            reconstructed = model(bx)
            loss = criterion(reconstructed, b_target)

            loss.backward()
            if max_grad_norm > 0:
                torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=max_grad_norm)
            optimizer.step()

            running_train_loss += loss.item()
            train_batches += 1

        avg_train_loss = running_train_loss / max(train_batches, 1)
        history["train_loss"].append(avg_train_loss)

        # --- Validation Phase ---
        val_loss = 0.0
        if val_loader is not None:
            model.eval()
            running_val_loss = 0.0
            val_batches = 0

            with torch.no_grad():
                for vx, v_target in val_loader:
                    vx = vx.to(dev)
                    v_target = v_target.to(dev)

                    reconstructed = model(vx)
                    loss = criterion(reconstructed, v_target)
                    running_val_loss += loss.item()
                    val_batches += 1

            val_loss = running_val_loss / max(val_batches, 1)
            history["val_loss"].append(val_loss)

            if verbose:
                print(
                    f"Epoch {epoch:02d}/{num_epochs:02d} | "
                    f"Train MSE: {avg_train_loss:.6f} | "
                    f"Val MSE: {val_loss:.6f}"
                )

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                best_state = copy.deepcopy(model.state_dict())
                epochs_no_improve = 0
                torch.save(best_state, checkpoint_path)
            else:
                epochs_no_improve += 1
                if epochs_no_improve >= patience:
                    if verbose:
                        print(
                            f"Early stopping triggered at epoch {epoch} "
                            f"(Best Val MSE: {best_val_loss:.6f})"
                        )
                    break
        else:
            if verbose:
                print(f"Epoch {epoch:02d}/{num_epochs:02d} | Train MSE: {avg_train_loss:.6f}")

    # Restore best weights
    if best_state is not None:
        model.load_state_dict(best_state)
    elif checkpoint_path.exists():
        model.load_state_dict(torch.load(checkpoint_path, map_location=dev))

    # Calibrate percentile threshold using training loader
    model.eval()
    all_scores: List[float] = []
    with torch.no_grad():
        for bx, _ in train_loader:
            bx = bx.to(dev)
            scores = model.compute_anomaly_score(bx).cpu().numpy().flatten()
            all_scores.extend(scores.tolist())

    if all_scores:
        scores_arr = np.array(all_scores)
        model.threshold_ = float(np.percentile(scores_arr, 99.0))
        model.scale_ = float(np.std(scores_arr)) + 1e-6
        if verbose:
            print(
                f"Autoencoder calibrated threshold (99th pct): {model.threshold_:.5f} | "
                f"Scale: {model.scale_:.5f}"
            )

    return model, history


def save_checkpoint(
    model: nn.Module,
    filepath: Union[str, Path],
    metadata: Optional[Dict[str, Any]] = None,
) -> None:
    """Save model state dictionary and optional metadata to disk.

    Args:
        model: PyTorch module.
        filepath: Destination path.
        metadata: Optional dictionary of hyperparams and metrics.
    """
    path = Path(filepath)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = model.state_dict()
    torch.save(payload, path)


def load_checkpoint(
    model: nn.Module,
    filepath: Union[str, Path],
    device: Union[str, torch.device] = "cpu",
) -> nn.Module:
    """Load checkpoint weights into a model instance.

    Args:
        model: Instantiated PyTorch module.
        filepath: Path to saved checkpoint file.
        device: Target execution device.

    Returns:
        Model with loaded weights.
    """
    path = Path(filepath)
    if not path.exists():
        raise FileNotFoundError(f"Checkpoint not found at: {path}")

    state_dict = torch.load(path, map_location=device)
    model.load_state_dict(state_dict)
    model.to(device)
    return model


def train_models_on_dataset(
    csv_path: Union[str, Path] = r"C:\Users\soman\Downloads\creditcard_1.csv",
    models_dir: Union[str, Path] = DEFAULT_MODELS_DIR,
    seed: int = 42,
    verbose: bool = True,
) -> Dict[str, Any]:
    """Train ResidualMLP and AnomalyAutoencoder on credit card transaction dataset.

    Executes full pipeline:
      1. Ingestion, 70/15/15 stratified split, RobustScaler fitting.
      2. PyTorch DataLoaders with batch size 1024.
      3. Supervised ResidualMLP training with BinaryFocalLoss and validation checkpointing.
      4. Unsupervised AnomalyAutoencoder training on legitimate records (y == 0).
      5. Evaluation on held-out test split (42,722 samples, 74 frauds).
      6. Saves checkpoints to models/residual_mlp_best.pt, models/resnet_mlp_best.pt,
         and models/autoencoder_best.pt.

    Args:
        csv_path: Path to creditcard_1.csv.
        models_dir: Directory to save checkpoints.
        seed: Random seed for reproducibility.
        verbose: Verbosity flag.

    Returns:
        Dictionary containing models, training histories, and test evaluation metrics.
    """
    from src.data_pipeline import (
        get_autoencoder_dataloader,
        get_dataloaders,
        load_and_preprocess_data,
    )

    set_seed(seed)
    models_dir = Path(models_dir)
    models_dir.mkdir(parents=True, exist_ok=True)

    if verbose:
        print(f"Loading and preprocessing data from {csv_path}...")
    X_train, X_val, X_test, y_train, y_val, y_test, scaler_dict = load_and_preprocess_data(
        csv_path, random_state=seed
    )

    train_loader, val_loader, test_loader = get_dataloaders(
        X_train, y_train, X_val, y_val, X_test, y_test, batch_size=1024, shuffle_train=True
    )
    ae_train_loader = get_autoencoder_dataloader(
        X_train, y_train, batch_size=1024, shuffle=True
    )

    # 1. Train Residual MLP
    if verbose:
        print("\n" + "=" * 60)
        print("Training Deep Residual MLP (Binary Focal Loss, alpha=0.25, gamma=2.0)")
        print("=" * 60)

    mlp_ckpt = models_dir / "residual_mlp_best.pt"
    mlp_model, mlp_history = train_residual_mlp(
        train_loader=train_loader,
        val_loader=val_loader,
        num_epochs=20,
        batch_size=1024,
        learning_rate=1e-3,
        weight_decay=1e-4,
        gamma=2.0,
        alpha=0.25,
        patience=5,
        checkpoint_path=mlp_ckpt,
        verbose=verbose,
    )

    # Cross-compatibility checkpoint
    alt_mlp_ckpt = models_dir / "resnet_mlp_best.pt"
    torch.save(mlp_model.state_dict(), alt_mlp_ckpt)

    test_probs = mlp_model.predict_proba(X_test)
    test_pr_auc = float(average_precision_score(y_test, test_probs))
    test_roc_auc = float(roc_auc_score(y_test, test_probs))

    if verbose:
        print(f"\n[ResidualMLP Held-Out Test Evaluation]")
        print(f"  - PR-AUC (Average Precision): {test_pr_auc:.4f} (Target: >= 0.85)")
        print(f"  - ROC-AUC:                   {test_roc_auc:.4f} (Target: >= 0.97)")

    # 2. Train Anomaly Autoencoder
    if verbose:
        print("\n" + "=" * 60)
        print("Training Unsupervised Anomaly Autoencoder (30->16->8->4->8->16->30)")
        print("=" * 60)

    ae_ckpt = models_dir / "autoencoder_best.pt"
    ae_model, ae_history = train_autoencoder(
        train_loader=ae_train_loader,
        X_val=X_val,
        y_val=y_val,
        num_epochs=15,
        batch_size=1024,
        learning_rate=1e-3,
        weight_decay=1e-5,
        patience=5,
        checkpoint_path=ae_ckpt,
        verbose=verbose,
    )

    ae_scores = ae_model.compute_anomaly_score(X_test).cpu().numpy()
    ae_pr_auc = float(average_precision_score(y_test, ae_scores))
    ae_roc_auc = float(roc_auc_score(y_test, ae_scores))

    if verbose:
        print(f"\n[Autoencoder Held-Out Test Evaluation]")
        print(f"  - Reconstruction Anomaly PR-AUC:  {ae_pr_auc:.4f}")
        print(f"  - Reconstruction Anomaly ROC-AUC: {ae_roc_auc:.4f}")

    return {
        "residual_mlp": {
            "model": mlp_model,
            "history": mlp_history,
            "test_pr_auc": test_pr_auc,
            "test_roc_auc": test_roc_auc,
            "checkpoint_path": str(mlp_ckpt),
        },
        "autoencoder": {
            "model": ae_model,
            "history": ae_history,
            "test_pr_auc": ae_pr_auc,
            "test_roc_auc": ae_roc_auc,
            "checkpoint_path": str(ae_ckpt),
        },
    }


if __name__ == "__main__":
    train_models_on_dataset()

