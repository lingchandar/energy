"""
QuantAlpha AI — Price Prediction Transformer
==============================================
Multi-head self-attention Transformer encoder for time-series price
prediction.  Outputs expected return, upward probability, and
suggested holding period.

Architecture:
    Input (seq_len × n_features)
        → Linear projection to d_model
        → Positional Encoding (sinusoidal)
        → TransformerEncoder (N layers, H heads)
        → Aggregate (mean over sequence)
        → Output head → [expected_return, upward_prob, holding_days]
"""

from __future__ import annotations

import logging
import math
from typing import Optional

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

from app.ml.core.config import TransformerConfig

logger = logging.getLogger(__name__)


class PositionalEncoding(nn.Module):
    """Sinusoidal positional encoding for time-series ordering."""

    def __init__(self, d_model: int, max_len: int = 500, dropout: float = 0.1):
        super().__init__()
        self.dropout = nn.Dropout(p=dropout)

        pe = torch.zeros(max_len, d_model)
        position = torch.arange(0, max_len, dtype=torch.float).unsqueeze(1)
        div_term = torch.exp(
            torch.arange(0, d_model, 2).float() * (-math.log(10000.0) / d_model)
        )
        pe[:, 0::2] = torch.sin(position * div_term)
        pe[:, 1::2] = torch.cos(position * div_term)
        pe = pe.unsqueeze(0)  # (1, max_len, d_model)
        self.register_buffer("pe", pe)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (batch, seq_len, d_model)
        x = x + self.pe[:, :x.size(1), :]
        return self.dropout(x)


class PriceTransformer(nn.Module):
    """
    Transformer encoder for price prediction.

    Parameters
    ----------
    n_features : int
        Number of input features per time step.
    config : TransformerConfig
        Model hyperparameters.
    """

    def __init__(self, n_features: int, config: Optional[TransformerConfig] = None):
        super().__init__()
        cfg = config or TransformerConfig()
        self.config = cfg

        # Input projection
        self.input_proj = nn.Linear(n_features, cfg.d_model)

        # Positional encoding
        self.pos_encoder = PositionalEncoding(
            cfg.d_model, max_len=cfg.max_seq_length, dropout=cfg.dropout,
        )

        # Transformer encoder
        encoder_layer = nn.TransformerEncoderLayer(
            d_model=cfg.d_model,
            nhead=cfg.n_heads,
            dim_feedforward=cfg.d_ff,
            dropout=cfg.dropout,
            batch_first=True,
            activation="gelu",
        )
        self.encoder = nn.TransformerEncoder(
            encoder_layer, num_layers=cfg.n_encoder_layers,
        )

        # Layer normalisation
        self.norm = nn.LayerNorm(cfg.d_model)

        # Output heads
        self.return_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),  # expected_return
        )
        self.prob_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
            nn.Sigmoid(),  # upward_probability [0,1]
        )
        self.holding_head = nn.Sequential(
            nn.Linear(cfg.d_model, cfg.d_model // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.d_model // 2, 1),
            nn.Softplus(),  # positive holding days
        )

    def forward(self, x: torch.Tensor) -> dict[str, torch.Tensor]:
        """
        Forward pass.

        Parameters
        ----------
        x : Tensor of shape (batch, seq_len, n_features)

        Returns
        -------
        dict with keys: expected_return, upward_prob, holding_days
            Each of shape (batch, 1).
        """
        # Project to d_model
        x = self.input_proj(x)
        x = self.pos_encoder(x)

        # Transformer encoding
        x = self.encoder(x)
        x = self.norm(x)

        # Aggregate: mean over sequence
        x = x.mean(dim=1)  # (batch, d_model)

        return {
            "expected_return": self.return_head(x),
            "upward_prob": self.prob_head(x),
            "holding_days": self.holding_head(x),
        }


# ───────────────────────────────────────────────────────────────────────
# Dataset
# ───────────────────────────────────────────────────────────────────────

class PriceDataset(Dataset):
    """
    Sliding-window dataset for time-series prediction.

    Creates windows of ``seq_length`` from the feature matrix
    with corresponding targets.
    """

    def __init__(
        self,
        features: np.ndarray,
        targets: Optional[np.ndarray] = None,
        seq_length: int = 60,
    ):
        """
        Parameters
        ----------
        features : np.ndarray of shape (n_timesteps, n_features)
        targets : np.ndarray of shape (n_timesteps, 3), optional
            Columns: [forward_return, is_positive, holding_days].
        seq_length : int
            Window size.
        """
        self.features = torch.FloatTensor(features)
        self.targets = torch.FloatTensor(targets) if targets is not None else None
        self.seq_length = seq_length

    def __len__(self) -> int:
        return max(0, len(self.features) - self.seq_length)

    def __getitem__(self, idx: int) -> tuple:
        x = self.features[idx : idx + self.seq_length]
        if self.targets is not None:
            # Target is at the end of the window
            y = self.targets[idx + self.seq_length - 1]
            return x, y
        return (x,)


# ───────────────────────────────────────────────────────────────────────
# Training Loop
# ───────────────────────────────────────────────────────────────────────

def train_transformer(
    model: PriceTransformer,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Optional[TransformerConfig] = None,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """
    Train the PriceTransformer with combined MSE + BCE loss.

    Returns metrics dict: {train_loss, val_loss, val_accuracy, ...}.
    """
    cfg = config or TransformerConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=cfg.learning_rate * 10,
        epochs=cfg.max_epochs,
        steps_per_epoch=len(train_loader),
    )

    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()

    best_val_loss = float("inf")
    patience_counter = 0
    history: dict[str, list[float]] = {"train_loss": [], "val_loss": []}

    for epoch in range(cfg.max_epochs):
        # --- Train ---
        model.train()
        epoch_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x = batch_x.to(device)
            batch_y = batch_y.to(device)

            out = model(batch_x)
            loss = (
                mse_loss(out["expected_return"].squeeze(), batch_y[:, 0])
                + bce_loss(out["upward_prob"].squeeze(), batch_y[:, 1])
                + 0.1 * mse_loss(out["holding_days"].squeeze(), batch_y[:, 2])
            )

            optimizer.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            optimizer.step()
            scheduler.step()
            epoch_loss += loss.item()

        avg_train = epoch_loss / max(len(train_loader), 1)
        history["train_loss"].append(avg_train)

        # --- Validate ---
        model.eval()
        val_loss_total = 0.0
        correct = 0
        total = 0
        with torch.no_grad():
            for batch_x, batch_y in val_loader:
                batch_x = batch_x.to(device)
                batch_y = batch_y.to(device)
                out = model(batch_x)
                loss = (
                    mse_loss(out["expected_return"].squeeze(), batch_y[:, 0])
                    + bce_loss(out["upward_prob"].squeeze(), batch_y[:, 1])
                )
                val_loss_total += loss.item()
                preds = (out["upward_prob"].squeeze() > 0.5).float()
                correct += (preds == batch_y[:, 1]).sum().item()
                total += len(batch_y)

        avg_val = val_loss_total / max(len(val_loader), 1)
        val_acc = correct / max(total, 1)
        history["val_loss"].append(avg_val)

        if epoch % 10 == 0:
            logger.info(
                "Epoch %d: train=%.4f val=%.4f acc=%.4f",
                epoch, avg_train, avg_val, val_acc,
            )

        # Early stopping
        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                logger.info("Early stopping at epoch %d", epoch)
                break

    return {
        "train_loss": history["train_loss"][-1],
        "val_loss": best_val_loss,
        "val_accuracy": val_acc,
        "epochs_trained": epoch + 1,
    }
