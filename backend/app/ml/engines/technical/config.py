"""
QuantAlpha AI — Technical Engine Configuration
================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ml.core.types import TradingMode


@dataclass
class TechnicalEngineConfig:
    """Hyperparameters for the Technical Engine."""

    # Transformer vs LSTM blend weights per trading mode
    transformer_weight: dict[TradingMode, float] = field(default_factory=lambda: {
        TradingMode.SWING: 0.50,
        TradingMode.POSITION: 0.65,
        TradingMode.LONG_TERM: 0.70,
    })
    lstm_weight: dict[TradingMode, float] = field(default_factory=lambda: {
        TradingMode.SWING: 0.50,
        TradingMode.POSITION: 0.35,
        TradingMode.LONG_TERM: 0.30,
    })

    # Lookback window size per mode (trading days)
    lookback_periods: dict[TradingMode, int] = field(default_factory=lambda: {
        TradingMode.SWING: 30,
        TradingMode.POSITION: 60,
        TradingMode.LONG_TERM: 120,
    })

    # Forward-return horizon for training target
    target_horizons: dict[TradingMode, int] = field(default_factory=lambda: {
        TradingMode.SWING: 10,
        TradingMode.POSITION: 60,
        TradingMode.LONG_TERM: 252,
    })
