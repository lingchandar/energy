"""
QuantAlpha AI — Prediction / Fusion Engine
============================================
Meta-model that fuses all specialist engine scores into a final
actionable recommendation with entry/exit zones.

Two fusion modes:
1. **Weighted ensemble** (default) — mode-specific static weights.
2. **Meta-model** (activated once sufficient decision data exists) —
   gradient-boosted learner trained on historical outcomes.
"""

from __future__ import annotations

import logging
import time
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.config import (
    DEFAULT_ENGINE_WEIGHTS,
    RECOMMENDATION_THRESHOLDS,
    DEFAULT_HOLDING_DAYS,
)
from app.ml.core.types import (
    EngineOutput,
    EngineType,
    Recommendation,
    RecommendationOutput,
    TradingMode,
    TrainingResult,
)
from app.ml.engines.prediction.zone_calculator import ZoneCalculator, ZoneResult

logger = logging.getLogger(__name__)

# Optional: meta-model uses XGBoost
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    xgb = None  # type: ignore[assignment]
    XGB_AVAILABLE = False


class PredictionEngine(BaseEngine):
    """
    Fuses 7 specialist engine scores into a final recommendation.

    The Explainability engine is NOT included in the fusion — it runs
    after fusion to generate the rationale.
    """

    FUSABLE_ENGINES: list[EngineType] = [
        EngineType.FUNDAMENTAL,
        EngineType.CASH_FLOW,
        EngineType.TECHNICAL,
        EngineType.SENTIMENT,
        EngineType.MACRO,
        EngineType.SECTOR,
        EngineType.RISK,
    ]

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(
            engine_type=EngineType.PREDICTION,
            model_version=model_version,
        )
        self.zone_calc = ZoneCalculator()
        self._meta_model: Optional[object] = None
        self._fusion_mode: str = "weighted"  # or "meta_model"

    # ─── Scoring ──────────────────────────────────────────────────────

    async def compute_score(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
        engine_scores: Optional[dict[EngineType, EngineOutput]] = None,
        current_price: float = 0.0,
        atr: float = 0.0,
    ) -> EngineOutput:
        """
        Fuse engine scores into a composite recommendation.

        Parameters
        ----------
        engine_scores : dict[EngineType, EngineOutput]
            Scores from all available specialist engines.
        current_price : float
            Current market price for zone computation.
        atr : float
            14-period ATR for zone computation.
        """
        if engine_scores is None:
            engine_scores = {}

        try:
            if self._fusion_mode == "meta_model" and self._meta_model:
                composite = self._meta_model_fusion(engine_scores, trading_mode)
            else:
                composite = self._weighted_fusion(engine_scores, trading_mode)

            # Map score to recommendation
            recommendation = self._score_to_recommendation(composite["score"])
            confidence = composite["confidence"]

            # Compute zones
            zones: Optional[ZoneResult] = None
            if current_price > 0 and atr > 0:
                zones = self.zone_calc.compute_zones(
                    current_price=current_price,
                    atr=atr,
                    trading_mode=trading_mode,
                    signal_strength=confidence,
                )

            # Build recommendation output
            rec_output = RecommendationOutput(
                company_id=company_id,
                trading_mode=trading_mode,
                composite_score=composite["score"],
                confidence_pct=confidence * 100,
                recommendation=recommendation,
                entry_price_low=zones.entry_price_low if zones else current_price,
                entry_price_high=zones.entry_price_high if zones else current_price,
                stop_loss=zones.stop_loss if zones else 0,
                targets=zones.targets if zones else [],
                risk_reward_ratio=zones.risk_reward_ratio if zones else 0,
                expected_holding_days=DEFAULT_HOLDING_DAYS[trading_mode],
                rationale="",  # Filled by ExplainabilityEngine
                engine_weights=composite["weights"],
                engine_scores={k.value: v for k, v in engine_scores.items()},
            )

            return self._make_output(
                company_id=company_id,
                score=composite["score"],
                confidence=confidence,
                components=composite["breakdown"],
                metadata={"recommendation": rec_output},
            )

        except Exception:
            logger.exception("Fusion scoring failed for %s", company_id)
            return self._make_fallback_output(company_id)

    def _weighted_fusion(
        self,
        engine_scores: dict[EngineType, EngineOutput],
        trading_mode: TradingMode,
    ) -> dict:
        """Apply mode-specific static weights to engine scores."""
        weights = DEFAULT_ENGINE_WEIGHTS.get(trading_mode, {})
        weighted_sum = 0.0
        total_weight = 0.0
        confidence_sum = 0.0
        breakdown: dict[str, float] = {}

        for engine_type in self.FUSABLE_ENGINES:
            w = weights.get(engine_type, 0.0)
            if engine_type in engine_scores:
                output = engine_scores[engine_type]
                weighted_sum += w * output.score
                confidence_sum += w * output.confidence
                total_weight += w
                breakdown[engine_type.value] = round(output.score, 2)
            # If engine not available, skip (weight redistributed below)

        if total_weight > 0:
            # Normalise to account for missing engines
            composite_score = weighted_sum / total_weight
            composite_confidence = confidence_sum / total_weight
            # Adjust weights to sum to 1.0
            normalised_weights = {
                k.value: round(v / total_weight, 4)
                for k, v in weights.items()
                if k in engine_scores
            }
        else:
            composite_score = 50.0
            composite_confidence = 0.0
            normalised_weights = {}

        return {
            "score": round(composite_score, 2),
            "confidence": round(composite_confidence, 4),
            "weights": normalised_weights,
            "breakdown": breakdown,
        }

    def _meta_model_fusion(
        self,
        engine_scores: dict[EngineType, EngineOutput],
        trading_mode: TradingMode,
    ) -> dict:
        """Use trained meta-model for non-linear score fusion."""
        # Feature vector: engine scores + confidences
        features = []
        for et in self.FUSABLE_ENGINES:
            if et in engine_scores:
                features.extend([engine_scores[et].score, engine_scores[et].confidence])
            else:
                features.extend([50.0, 0.0])

        X = pd.DataFrame([features])
        pred = self._meta_model.predict(X)[0]  # type: ignore[union-attr]
        score = float(np.clip(pred * 20, 0, 100))  # quintile → 0-100

        return {
            "score": round(score, 2),
            "confidence": 0.7,  # Meta-model confidence
            "weights": {"meta_model": 1.0},
            "breakdown": {
                et.value: round(engine_scores[et].score, 2)
                for et in self.FUSABLE_ENGINES if et in engine_scores
            },
        }

    @staticmethod
    def _score_to_recommendation(score: float) -> Recommendation:
        """Map composite score to a recommendation label."""
        for label, (low, high) in RECOMMENDATION_THRESHOLDS.items():
            if low <= score < high:
                return Recommendation(label)
        return Recommendation.HOLD

    # ─── Training ─────────────────────────────────────────────────────

    def train(
        self,
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> TrainingResult:
        """
        Train the meta-model on historical engine_scores → actual_return data.

        The training data should have columns for each engine score and
        confidence, plus an ``actual_return`` target column.
        """
        if not XGB_AVAILABLE:
            logger.warning("XGBoost unavailable, cannot train meta-model")
            return TrainingResult(
                engine_type=self.engine_type,
                model_version=self.model_version,
            )

        start_time = time.time()
        feature_cols = [
            col for col in training_data.columns if col != "actual_return"
        ]
        X_train = training_data[feature_cols].fillna(50)
        y_train = training_data["actual_return"]
        X_val = validation_data[feature_cols].fillna(50)
        y_val = validation_data["actual_return"]

        self._meta_model = xgb.XGBRegressor(
            n_estimators=300,
            max_depth=4,
            learning_rate=0.05,
            early_stopping_rounds=30,
            random_state=42,
        )
        self._meta_model.fit(
            X_train, y_train,
            eval_set=[(X_val, y_val)],
            verbose=False,
        )
        self._fusion_mode = "meta_model"
        self._is_trained = True

        preds = self._meta_model.predict(X_val)
        rmse = float(np.sqrt(np.mean((preds - y_val) ** 2)))

        return TrainingResult(
            engine_type=self.engine_type,
            model_version=self.model_version,
            metrics={"rmse": rmse},
            params={"trading_mode": trading_mode.value},
            training_samples=len(X_train),
            validation_samples=len(X_val),
            training_duration_seconds=time.time() - start_time,
        )

    def get_feature_importance(self) -> dict[str, float]:
        if self._fusion_mode == "meta_model" and self._meta_model:
            imp = self._meta_model.feature_importances_  # type: ignore[union-attr]
            names = [f"{et.value}_score" for et in self.FUSABLE_ENGINES]
            names += [f"{et.value}_confidence" for et in self.FUSABLE_ENGINES]
            return dict(zip(names, imp.tolist()))
        # Return static weights as "importance"
        return {k: v for k, v in DEFAULT_ENGINE_WEIGHTS.get(TradingMode.POSITION, {}).items()}
