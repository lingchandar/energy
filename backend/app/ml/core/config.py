"""
QuantAlpha AI — Global ML Configuration
=========================================
Centralised constants, thresholds, default weights, and training
parameters used across all engines.

Override per-engine via each engine's own ``config.py``.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from app.ml.core.types import EngineType, TradingMode


# ───────────────────────────────────────────────────────────────────────
# Score → Signal Thresholds
# ───────────────────────────────────────────────────────────────────────

BULLISH_THRESHOLD: float = 65.0   # score ≥ 65 → BULLISH
BEARISH_THRESHOLD: float = 35.0   # score ≤ 35 → BEARISH
# Between 35 and 65 → NEUTRAL

# ───────────────────────────────────────────────────────────────────────
# Score → Recommendation Mapping
# ───────────────────────────────────────────────────────────────────────

RECOMMENDATION_THRESHOLDS: dict[str, tuple[float, float]] = {
    "STRONG_BUY":  (80.0, 100.0),
    "BUY":         (65.0, 80.0),
    "HOLD":        (35.0, 65.0),
    "SELL":        (20.0, 35.0),
    "STRONG_SELL": (0.0, 20.0),
}

# ───────────────────────────────────────────────────────────────────────
# Default Engine Weights per Trading Mode (for weighted fusion)
# ───────────────────────────────────────────────────────────────────────
# Weights must sum to 1.0 per mode.  The Prediction (fusion) engine
# itself has 0 weight — it IS the fusion layer.

DEFAULT_ENGINE_WEIGHTS: dict[TradingMode, dict[EngineType, float]] = {
    TradingMode.SWING: {
        EngineType.TECHNICAL:    0.30,
        EngineType.SENTIMENT:    0.20,
        EngineType.RISK:         0.15,
        EngineType.MACRO:        0.10,
        EngineType.FUNDAMENTAL:  0.10,
        EngineType.CASH_FLOW:    0.05,
        EngineType.SECTOR:       0.05,
        EngineType.PREDICTION:   0.05,
    },
    TradingMode.POSITION: {
        EngineType.FUNDAMENTAL:  0.20,
        EngineType.TECHNICAL:    0.20,
        EngineType.CASH_FLOW:    0.15,
        EngineType.RISK:         0.15,
        EngineType.SENTIMENT:    0.10,
        EngineType.SECTOR:       0.10,
        EngineType.MACRO:        0.05,
        EngineType.PREDICTION:   0.05,
    },
    TradingMode.LONG_TERM: {
        EngineType.FUNDAMENTAL:  0.25,
        EngineType.CASH_FLOW:    0.20,
        EngineType.RISK:         0.15,
        EngineType.SECTOR:       0.10,
        EngineType.TECHNICAL:    0.10,
        EngineType.MACRO:        0.10,
        EngineType.SENTIMENT:    0.05,
        EngineType.PREDICTION:   0.05,
    },
}


# ───────────────────────────────────────────────────────────────────────
# Holding Period Defaults (trading days)
# ───────────────────────────────────────────────────────────────────────

DEFAULT_HOLDING_DAYS: dict[TradingMode, int] = {
    TradingMode.SWING: 10,        # 5-15 days
    TradingMode.POSITION: 90,     # ~3-4 months
    TradingMode.LONG_TERM: 365,   # ~1 year
}

HOLDING_DAY_RANGES: dict[TradingMode, tuple[int, int]] = {
    TradingMode.SWING: (5, 15),
    TradingMode.POSITION: (22, 132),    # 1-6 months
    TradingMode.LONG_TERM: (252, 1260), # 1-5 years
}


# ───────────────────────────────────────────────────────────────────────
# Training Configuration
# ───────────────────────────────────────────────────────────────────────

@dataclass
class TrainingConfig:
    """Global training defaults, overridable per engine."""

    # Walk-forward validation
    train_window_years: int = 5
    validation_window_months: int = 6
    test_window_months: int = 3

    # Walk-forward splits
    n_walk_forward_splits: int = 5

    # General
    random_seed: int = 42
    n_jobs: int = -1  # Use all CPU cores

    # Optuna
    optuna_n_trials: int = 100
    optuna_timeout_seconds: int = 3600  # 1 hour max per tuning session
    optuna_pruning: bool = True

    # MLflow
    mlflow_tracking_uri: str = "mlruns"
    mlflow_experiment_prefix: str = "quantalpha"

    # Feature engineering
    feature_cache_dir: str = ".feature_cache"


@dataclass
class GBTConfig:
    """Default hyperparameter ranges for gradient-boosted tree models."""

    # XGBoost defaults
    xgb_n_estimators: int = 500
    xgb_max_depth: int = 6
    xgb_learning_rate: float = 0.05
    xgb_subsample: float = 0.8
    xgb_colsample_bytree: float = 0.8
    xgb_reg_alpha: float = 0.1
    xgb_reg_lambda: float = 1.0
    xgb_early_stopping_rounds: int = 50

    # LightGBM defaults
    lgb_n_estimators: int = 500
    lgb_max_depth: int = -1  # unlimited
    lgb_num_leaves: int = 63
    lgb_learning_rate: float = 0.05
    lgb_subsample: float = 0.8
    lgb_colsample_bytree: float = 0.8
    lgb_reg_alpha: float = 0.1
    lgb_reg_lambda: float = 1.0
    lgb_early_stopping_rounds: int = 50

    # CatBoost defaults
    cat_iterations: int = 500
    cat_depth: int = 6
    cat_learning_rate: float = 0.05
    cat_l2_leaf_reg: float = 3.0
    cat_early_stopping_rounds: int = 50


@dataclass
class TransformerConfig:
    """Default hyperparameters for the price-prediction Transformer."""

    d_model: int = 128
    n_heads: int = 8
    n_encoder_layers: int = 4
    d_ff: int = 512
    dropout: float = 0.1
    max_seq_length: int = 120  # trading days lookback
    learning_rate: float = 1e-4
    weight_decay: float = 1e-5
    batch_size: int = 64
    max_epochs: int = 100
    patience: int = 10  # early stopping patience


@dataclass
class LSTMConfig:
    """Default hyperparameters for the short-term LSTM."""

    input_size: int = 64   # number of features
    hidden_size: int = 128
    num_layers: int = 2
    bidirectional: bool = True
    dropout: float = 0.2
    seq_length: int = 30   # trading days lookback (short-term)
    learning_rate: float = 1e-3
    weight_decay: float = 1e-5
    batch_size: int = 128
    max_epochs: int = 80
    patience: int = 8


# ───────────────────────────────────────────────────────────────────────
# Zone Calculator Configuration
# ───────────────────────────────────────────────────────────────────────

@dataclass
class ZoneConfig:
    """ATR-based entry/exit zone parameters per trading mode."""

    # ATR multiplier for entry zone half-width
    entry_atr_multiplier: dict[TradingMode, float] = field(default_factory=lambda: {
        TradingMode.SWING: 0.5,
        TradingMode.POSITION: 0.75,
        TradingMode.LONG_TERM: 1.0,
    })

    # ATR multiplier for stop-loss distance below entry
    stop_loss_atr_multiplier: dict[TradingMode, float] = field(default_factory=lambda: {
        TradingMode.SWING: 1.5,
        TradingMode.POSITION: 2.0,
        TradingMode.LONG_TERM: 2.5,
    })

    # Risk-reward ratios for target prices [T1, T2, T3]
    target_rr_ratios: list[float] = field(default_factory=lambda: [1.0, 2.0, 3.0])

    # ATR period (number of trading days)
    atr_period: int = 14
