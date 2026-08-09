"""
QuantAlpha AI — Short-Term LSTM Price Predictor
=================================================
Bidirectional LSTM optimised for swing-trading signals.
Shares the same output schema as the Transformer for seamless blending.
"""

from __future__ import annotations

import logging
from typing import Optional

import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from app.ml.core.config import LSTMConfig

logger = logging.getLogger(__name__)


class PriceLSTM(nn.Module):
    """
    Bidirectional LSTM for short-term price prediction.

    Parameters
    ----------
    n_features : int
        Number of input features per time step.
    config : LSTMConfig
        Model hyperparameters.
    """

    def __init__(self, n_features: int, config: Optional[LSTMConfig] = None):
        super().__init__()
        cfg = config or LSTMConfig()
        self.config = cfg

        self.lstm = nn.LSTM(
            input_size=n_features,
            hidden_size=cfg.hidden_size,
            num_layers=cfg.num_layers,
            bidirectional=cfg.bidirectional,
            dropout=cfg.dropout if cfg.num_layers > 1 else 0,
            batch_first=True,
        )

        lstm_output_size = cfg.hidden_size * (2 if cfg.bidirectional else 1)

        self.norm = nn.LayerNorm(lstm_output_size)
        self.dropout = nn.Dropout(cfg.dropout)

        # Output heads — same schema as Transformer
        self.return_head = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(lstm_output_size // 2, 1),
        )
        self.prob_head = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(lstm_output_size // 2, 1),
            nn.Sigmoid(),
        )
        self.holding_head = nn.Sequential(
            nn.Linear(lstm_output_size, lstm_output_size // 2),
            nn.GELU(),
            nn.Dropout(cfg.dropout),
            nn.Linear(lstm_output_size // 2, 1),
            nn.Softplus(),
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
        """
        lstm_out, _ = self.lstm(x)  # (batch, seq_len, hidden*2)

        # Use the last time-step output
        last_hidden = lstm_out[:, -1, :]  # (batch, hidden*2)
        last_hidden = self.norm(last_hidden)
        last_hidden = self.dropout(last_hidden)

        return {
            "expected_return": self.return_head(last_hidden),
            "upward_prob": self.prob_head(last_hidden),
            "holding_days": self.holding_head(last_hidden),
        }


def train_lstm(
    model: PriceLSTM,
    train_loader: DataLoader,
    val_loader: DataLoader,
    config: Optional[LSTMConfig] = None,
    device: Optional[torch.device] = None,
) -> dict[str, float]:
    """
    Train the PriceLSTM with combined MSE + BCE loss.

    Same training recipe as the Transformer for consistency.
    """
    cfg = config or LSTMConfig()
    device = device or torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = model.to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=cfg.learning_rate, weight_decay=cfg.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=cfg.max_epochs,
    )

    mse_loss = nn.MSELoss()
    bce_loss = nn.BCELoss()

    best_val_loss = float("inf")
    patience_counter = 0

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
            epoch_loss += loss.item()

        scheduler.step()
        avg_train = epoch_loss / max(len(train_loader), 1)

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

        if epoch % 10 == 0:
            logger.info(
                "LSTM Epoch %d: train=%.4f val=%.4f acc=%.4f",
                epoch, avg_train, avg_val, val_acc,
            )

        if avg_val < best_val_loss:
            best_val_loss = avg_val
            patience_counter = 0
        else:
            patience_counter += 1
            if patience_counter >= cfg.patience:
                logger.info("LSTM early stopping at epoch %d", epoch)
                break

    return {
        "train_loss": avg_train,
        "val_loss": best_val_loss,
        "val_accuracy": val_acc,
        "epochs_trained": epoch + 1,
    }
