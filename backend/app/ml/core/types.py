"""
QuantAlpha AI — ML Type Definitions
=====================================
Immutable dataclasses shared across all engines and the serving layer.
These types define the contract between engines, the fusion layer,
and the database persistence layer.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional


# ───────────────────────────────────────────────────────────────────────
# Re-use DB enums where they exist; define ML-only enums here.
# ───────────────────────────────────────────────────────────────────────

class EngineSignal(str, Enum):
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"


class Recommendation(str, Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


class TradingMode(str, Enum):
    SWING = "SWING"          # 5-15 days
    POSITION = "POSITION"    # 1-6 months
    LONG_TERM = "LONG_TERM"  # 1-5 years


class EngineType(str, Enum):
    FUNDAMENTAL = "FUNDAMENTAL"
    CASH_FLOW = "CASH_FLOW"
    TECHNICAL = "TECHNICAL"
    SENTIMENT = "SENTIMENT"
    MACRO = "MACRO"
    SECTOR = "SECTOR"
    RISK = "RISK"
    PREDICTION = "PREDICTION"
    EXPLAINABLE_AI = "EXPLAINABLE_AI"


# ───────────────────────────────────────────────────────────────────────
# Engine Output — produced by every specialist engine
# ───────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class EngineOutput:
    """
    Standard output from any of the 9 specialist engines.

    Attributes
    ----------
    company_id : str
        UUID of the company being scored.
    engine_type : EngineType
        Which engine produced this score.
    score : float
        Overall score in [0, 100].  Higher = more bullish.
    confidence : float
        Model confidence in [0.0, 1.0].
    signal : EngineSignal
        Categorical interpretation of the score.
    components : dict
        Sub-factor breakdown for explainability, e.g.:
        ``{"roe_score": 85, "debt_equity_score": 60, ...}``
    model_version : str
        Identifier for the model version that produced this score.
    computed_at : datetime
        UTC timestamp of computation.
    metadata : dict
        Any additional engine-specific data (predictions, warnings, etc.).
    """

    company_id: str
    engine_type: EngineType
    score: float
    confidence: float
    signal: EngineSignal
    components: dict = field(default_factory=dict)
    model_version: str = "v0.1.0"
    computed_at: datetime = field(default_factory=datetime.utcnow)
    metadata: dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        if not 0 <= self.score <= 100:
            raise ValueError(f"Score must be in [0, 100], got {self.score}")
        if not 0 <= self.confidence <= 1:
            raise ValueError(f"Confidence must be in [0, 1], got {self.confidence}")


# ───────────────────────────────────────────────────────────────────────
# Prediction Output — sub-result from Technical / Prediction engines
# ───────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class PredictionOutput:
    """
    Price-prediction result from the Technical or Prediction engine.

    Attributes
    ----------
    expected_return_pct : float
        Expected percentage return over the holding period.
    upward_probability : float
        Probability of positive return in [0, 1].
    expected_holding_days : int
        Suggested holding period in trading days.
    return_range_low : float
        Lower bound of the predicted return range (e.g., 5th percentile).
    return_range_high : float
        Upper bound of the predicted return range (e.g., 95th percentile).
    """

    expected_return_pct: float
    upward_probability: float
    expected_holding_days: int
    return_range_low: float
    return_range_high: float


# ───────────────────────────────────────────────────────────────────────
# Recommendation Output — final fused output
# ───────────────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RecommendationOutput:
    """
    Final actionable recommendation produced by the Fusion + Explainability
    pipeline.  This maps 1:1 to the ``stock_recommendations`` DB table.

    Attributes
    ----------
    company_id : str
        UUID of the scored company.
    trading_mode : TradingMode
        Which mode this recommendation is for.
    composite_score : float
        Fused score in [0, 100].
    confidence_pct : float
        Overall confidence as a percentage.
    recommendation : Recommendation
        STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL.
    entry_price_low : float
        Lower bound of the suggested entry zone.
    entry_price_high : float
        Upper bound of the suggested entry zone.
    stop_loss : float
        Suggested stop-loss price.
    targets : list[float]
        Up to 3 target prices [T1, T2, T3] at increasing R:R.
    risk_reward_ratio : float
        (T1 − entry_mid) / (entry_mid − stop_loss).
    expected_holding_days : int
        Suggested holding period.
    rationale : str
        Natural-language explanation from the Explainability engine.
    engine_weights : dict[str, float]
        Weights used per engine in fusion, e.g. {"FUNDAMENTAL": 0.25, ...}.
    engine_scores : dict[str, EngineOutput]
        Individual engine outputs keyed by EngineType value.
    prediction : PredictionOutput | None
        Detailed prediction output, if available.
    """

    company_id: str
    trading_mode: TradingMode
    composite_score: float
    confidence_pct: float
    recommendation: Recommendation
    entry_price_low: float
    entry_price_high: float
    stop_loss: float
    targets: list[float]
    risk_reward_ratio: float
    expected_holding_days: int
    rationale: str
    engine_weights: dict = field(default_factory=dict)
    engine_scores: dict = field(default_factory=dict)
    prediction: Optional[PredictionOutput] = None


# ───────────────────────────────────────────────────────────────────────
# Training Result — returned by BaseEngine.train()
# ───────────────────────────────────────────────────────────────────────

@dataclass
class TrainingResult:
    """
    Result of a model training run.  Logged to MLflow.

    Attributes
    ----------
    engine_type : EngineType
        Which engine was trained.
    model_version : str
        Version string assigned to the trained model.
    metrics : dict
        Evaluation metrics, e.g. {"rmse": 0.12, "accuracy": 0.74, ...}.
    params : dict
        Hyperparameters used.
    artifact_path : str | None
        Path to the saved model artifact (MLflow or local).
    training_samples : int
        Number of training samples.
    validation_samples : int
        Number of validation samples.
    training_duration_seconds : float
        Wall-clock training time.
    """

    engine_type: EngineType
    model_version: str
    metrics: dict = field(default_factory=dict)
    params: dict = field(default_factory=dict)
    artifact_path: Optional[str] = None
    training_samples: int = 0
    validation_samples: int = 0
    training_duration_seconds: float = 0.0
