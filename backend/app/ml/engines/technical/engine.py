"""
QuantAlpha AI — Technical Engine
==================================
Transformer (primary) + LSTM (complementary) ensemble on 35
technical indicators for price prediction and scoring.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import DataLoader

from app.ml.core.base_engine import BaseEngine
from app.ml.core.config import TransformerConfig, LSTMConfig
from app.ml.core.feature_pipeline import FeaturePipeline
from app.ml.core.types import (
    EngineOutput,
    EngineType,
    PredictionOutput,
    TradingMode,
    TrainingResult,
)
from app.ml.engines.technical.config import TechnicalEngineConfig
from app.ml.engines.technical.features import TechnicalFeatureSet
from app.ml.engines.technical.transformer import (
    PriceDataset,
    PriceTransformer,
    train_transformer,
)
from app.ml.engines.technical.lstm import PriceLSTM, train_lstm

logger = logging.getLogger(__name__)


class TechnicalEngine(BaseEngine):
    """
    Technical analysis engine using Transformer + LSTM ensemble.

    Architecture::

        60-day OHLCV + 35 indicators
             ↓
        ┌─────────────┬──────────────┐
        │ Transformer │     LSTM     │
        │  (primary)  │ (short-term) │
        └──────┬──────┴──────┬───────┘
               │             │
          weight varies by TradingMode
               └─── Blend ───┘
                      ↓
              Technical Score 0-100
              + PredictionOutput
    """

    def __init__(
        self,
        model_version: str = "v0.1.0",
        config: Optional[TechnicalEngineConfig] = None,
    ):
        super().__init__(
            engine_type=EngineType.TECHNICAL,
            model_version=model_version,
        )
        self.config = config or TechnicalEngineConfig()
        self.feature_set = TechnicalFeatureSet()
        self.pipeline = FeaturePipeline(cache_dir=".feature_cache/technical")

        self._transformer: Optional[PriceTransformer] = None
        self._lstm: Optional[PriceLSTM] = None
        self._device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        self._n_features: int = len(self.feature_set.feature_names)

    # ─── Training ─────────────────────────────────────────────────────

    def train(
        self,
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> TrainingResult:
        """
        Train both Transformer and LSTM on technical indicators.

        Parameters
        ----------
        training_data : pd.DataFrame
            Must contain feature columns + target columns:
            ``forward_return``, ``is_positive`` (0/1), ``holding_days``.
        validation_data : pd.DataFrame
            Same schema, temporally after training_data.
        trading_mode : TradingMode
            Determines lookback and target horizon.
        """
        start_time = time.time()
        feature_cols = self.feature_set.feature_names
        target_cols = ["forward_return", "is_positive", "holding_days"]
        lookback = self.config.lookback_periods[trading_mode]
        metrics: dict[str, float] = {}

        # Prepare numpy arrays
        X_train = training_data[feature_cols].fillna(0).values
        y_train = training_data[target_cols].fillna(0).values
        X_val = validation_data[feature_cols].fillna(0).values
        y_val = validation_data[target_cols].fillna(0).values

        # Normalise features (fit on train, apply to val)
        mean = X_train.mean(axis=0)
        std = X_train.std(axis=0) + 1e-8
        X_train = (X_train - mean) / std
        X_val = (X_val - mean) / std
        self._feature_mean = mean
        self._feature_std = std

        # --- Train Transformer ---
        logger.info("Training Transformer (lookback=%d)...", lookback)
        transformer_cfg = TransformerConfig(max_seq_length=lookback)
        self._transformer = PriceTransformer(self._n_features, transformer_cfg)

        train_ds = PriceDataset(X_train, y_train, seq_length=lookback)
        val_ds = PriceDataset(X_val, y_val, seq_length=lookback)
        train_loader = DataLoader(train_ds, batch_size=64, shuffle=True, drop_last=True)
        val_loader = DataLoader(val_ds, batch_size=64, shuffle=False)

        t_metrics = train_transformer(
            self._transformer, train_loader, val_loader, transformer_cfg, self._device,
        )
        for k, v in t_metrics.items():
            metrics[f"transformer_{k}"] = v

        # --- Train LSTM ---
        lstm_lookback = min(lookback, 30)  # LSTM uses shorter window
        logger.info("Training LSTM (lookback=%d)...", lstm_lookback)
        lstm_cfg = LSTMConfig(input_size=self._n_features, seq_length=lstm_lookback)
        self._lstm = PriceLSTM(self._n_features, lstm_cfg)

        train_ds_lstm = PriceDataset(X_train, y_train, seq_length=lstm_lookback)
        val_ds_lstm = PriceDataset(X_val, y_val, seq_length=lstm_lookback)
        train_loader_lstm = DataLoader(train_ds_lstm, batch_size=128, shuffle=True, drop_last=True)
        val_loader_lstm = DataLoader(val_ds_lstm, batch_size=128, shuffle=False)

        l_metrics = train_lstm(
            self._lstm, train_loader_lstm, val_loader_lstm, lstm_cfg, self._device,
        )
        for k, v in l_metrics.items():
            metrics[f"lstm_{k}"] = v

        self._is_trained = True
        duration = time.time() - start_time

        return TrainingResult(
            engine_type=self.engine_type,
            model_version=self.model_version,
            metrics=metrics,
            params={
                "trading_mode": trading_mode.value,
                "lookback": lookback,
                "lstm_lookback": lstm_lookback,
            },
            training_samples=len(X_train),
            validation_samples=len(X_val),
            training_duration_seconds=duration,
        )

    def load_weights(self, transformer_path: str, lstm_path: str, lookback: int = 90) -> None:
        """Load trained weights from disk and initialize models."""
        # Initialize Transformer
        transformer_cfg = TransformerConfig(max_seq_length=lookback)
        self._transformer = PriceTransformer(self._n_features, transformer_cfg)
        self._transformer.load_state_dict(torch.load(transformer_path, map_location=self._device, weights_only=True))
        self._transformer.to(self._device)
        self._transformer.eval()

        # Initialize LSTM
        lstm_lookback = min(lookback, 30)
        lstm_cfg = LSTMConfig(input_size=self._n_features, seq_length=lstm_lookback)
        self._lstm = PriceLSTM(self._n_features, lstm_cfg)
        self._lstm.load_state_dict(torch.load(lstm_path, map_location=self._device, weights_only=True))
        self._lstm.to(self._device)
        self._lstm.eval()
        
        # Initialize default scaler (will be calibrated by API later)
        self._feature_mean = np.zeros(self._n_features)
        self._feature_std = np.ones(self._n_features)
        self._is_trained = True
        logger.info("Loaded PyTorch weights successfully.")
        
    def calibrate_scaler(self, df: pd.DataFrame) -> None:
        """Calibrate the feature normalization scaler using a reference dataset."""
        logger.info("Calibrating scalers...")
        X = df[self.feature_set.feature_names].fillna(0).values
        self._feature_mean = X.mean(axis=0)
        self._feature_std = X.std(axis=0) + 1e-8

    # ─── Inference ────────────────────────────────────────────────────

    async def compute_score(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
    ) -> EngineOutput:
        """
        Score a single company using blended Transformer + LSTM predictions.
        """
        try:
            features = self.pipeline.compute(
                feature_set=self.feature_set,
                raw_data={},  # DataLoader populates in production
                company_id=company_id,
                target_date=target_date,
            )

            if not self._is_trained or features.empty:
                return self._indicator_heuristic(company_id, features)

            lookback = self.config.lookback_periods[trading_mode]
            X = features[self.feature_set.feature_names].fillna(0).values

            # Normalise
            if hasattr(self, "_feature_mean"):
                X = (X - self._feature_mean) / (self._feature_std + 1e-8)

            # Ensure we have enough data
            if len(X) < lookback:
                return self._indicator_heuristic(company_id, features)

            # Use last `lookback` rows
            X_window = X[-lookback:]

            # Transformer prediction
            t_pred = self._predict_model(self._transformer, X_window)

            # LSTM prediction (shorter window)
            lstm_lookback = min(lookback, 30)
            X_lstm = X[-lstm_lookback:]
            l_pred = self._predict_model(self._lstm, X_lstm)

            # Blend
            t_w = self.config.transformer_weight[trading_mode]
            l_w = self.config.lstm_weight[trading_mode]

            blended_return = t_w * t_pred["expected_return"] + l_w * l_pred["expected_return"]
            blended_prob = t_w * t_pred["upward_prob"] + l_w * l_pred["upward_prob"]
            blended_hold = t_w * t_pred["holding_days"] + l_w * l_pred["holding_days"]

            # Score = upward_probability * 50 + normalised_return * 50
            # Normalise return: assume typical range [-20%, +20%]
            norm_return = np.clip(blended_return / 20.0, -1, 1)
            score = blended_prob * 50 + (norm_return + 1) / 2 * 50

            # Confidence from agreement between models
            agreement = 1 - abs(t_pred["upward_prob"] - l_pred["upward_prob"])
            confidence = blended_prob * 0.5 + agreement * 0.5

            prediction = PredictionOutput(
                expected_return_pct=float(blended_return),
                upward_probability=float(blended_prob),
                expected_holding_days=max(1, int(blended_hold)),
                return_range_low=float(blended_return - abs(blended_return) * 0.5),
                return_range_high=float(blended_return + abs(blended_return) * 0.5),
            )

            return self._make_output(
                company_id=company_id,
                score=float(score),
                confidence=float(confidence),
                components={
                    "transformer_return": float(t_pred["expected_return"]),
                    "transformer_prob": float(t_pred["upward_prob"]),
                    "lstm_return": float(l_pred["expected_return"]),
                    "lstm_prob": float(l_pred["upward_prob"]),
                    "blend_weights": {"transformer": t_w, "lstm": l_w},
                },
                metadata={"prediction": prediction.__dict__},
            )

        except Exception:
            logger.exception("Technical scoring failed for %s", company_id)
            return self._make_fallback_output(company_id)

    def _predict_model(
        self, model: torch.nn.Module, X: np.ndarray,
    ) -> dict[str, float]:
        """Run inference on a single window."""
        model.eval()
        model.to(self._device)
        with torch.no_grad():
            x = torch.FloatTensor(X).unsqueeze(0).to(self._device)
            out = model(x)
        return {
            "expected_return": float(out["expected_return"].squeeze().cpu()),
            "upward_prob": float(out["upward_prob"].squeeze().cpu()),
            "holding_days": float(out["holding_days"].squeeze().cpu()),
        }

    def _indicator_heuristic(
        self, company_id: str, features: pd.DataFrame,
    ) -> EngineOutput:
        """RSI + MACD + SMA heuristic when model isn't trained."""
        if features.empty:
            return self._make_fallback_output(company_id)

        row = features.iloc[-1]
        rsi = row.get("rsi_14", 50)
        macd_h = row.get("macd_histogram", 0)
        sma_ratio = row.get("price_to_sma_200_ratio", 1.0)

        # RSI contribution: 0→100 maps 30→70 in RSI to 0→100 in score
        rsi_score = np.clip((rsi - 30) / 40 * 100, 0, 100) * 0.4

        # MACD contribution: positive histogram → bullish
        macd_score = np.clip(50 + macd_h * 10, 0, 100) * 0.3

        # SMA contribution: above SMA200 → bullish
        sma_score = np.clip(sma_ratio * 50, 0, 100) * 0.3

        score = rsi_score + macd_score + sma_score
        return self._make_output(
            company_id=company_id,
            score=float(score),
            confidence=0.25,
            components={"method": "heuristic", "rsi_14": float(rsi)},
        )

    def get_feature_importance(self) -> dict[str, float]:
        """Return indicator group importances."""
        groups = {
            "trend": 0.30,
            "momentum": 0.25,
            "volatility": 0.20,
            "volume": 0.15,
            "market_context": 0.10,
        }
        return groups
