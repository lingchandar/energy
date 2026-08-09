"""
QuantAlpha AI — Explainability Engine
=======================================
Orchestrates SHAP computation and natural-language narration.
This engine runs AFTER the Fusion engine — it doesn't contribute
to the composite score, but generates the rationale.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.types import (
    EngineOutput,
    EngineType,
    TradingMode,
    TrainingResult,
)
from app.ml.engines.explainability.shap_explainer import ShapExplainer
from app.ml.engines.explainability.narrator import TemplateNarrator

logger = logging.getLogger(__name__)


class ExplainabilityEngine(BaseEngine):
    """
    Meta-engine that generates human-readable explanations.

    Does NOT produce a meaningful score — its output is the
    ``rationale_summary`` text in the metadata.

    Pipeline::

        Engine Scores + Feature Data
            → SHAP: top contributing features
            → Fusion Explainer: engine contributions
            → Narrator: natural-language summary
            → metadata["rationale"]
    """

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(
            engine_type=EngineType.EXPLAINABLE_AI,
            model_version=model_version,
        )
        self.shap_explainer = ShapExplainer()
        self.narrator = TemplateNarrator()
        self._is_trained = True  # Meta-engine, always "trained"

    async def compute_score(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
        company_symbol: str = "",
        composite_score: float = 50.0,
        recommendation: str = "HOLD",
        engine_scores: Optional[dict[EngineType, EngineOutput]] = None,
        engine_weights: Optional[dict[str, float]] = None,
        zones: Optional[dict] = None,
        engine_models: Optional[dict[EngineType, object]] = None,
        engine_features: Optional[dict[EngineType, pd.DataFrame]] = None,
    ) -> EngineOutput:
        """
        Generate explanation for a recommendation.

        Parameters
        ----------
        company_symbol : str
            Stock ticker for narration.
        composite_score : float
            Fused score from PredictionEngine.
        recommendation : str
            STRONG_BUY / BUY / etc.
        engine_scores : dict
            Individual engine outputs.
        engine_weights : dict
            Weights used in fusion.
        zones : dict
            Price zones.
        engine_models : dict, optional
            Trained models for SHAP computation.
        engine_features : dict, optional
            Feature DataFrames per engine for SHAP.
        """
        engine_scores = engine_scores or {}
        engine_weights = engine_weights or {}

        try:
            # SHAP explanations (if models and features available)
            top_features: list[tuple] = []
            if engine_models and engine_features:
                for et, model in engine_models.items():
                    if et in engine_features:
                        result = self.shap_explainer.explain_engine(
                            model=model,
                            features=engine_features[et],
                            engine_type=et,
                            top_n=3,
                        )
                        top_features.extend(result.get("top_features", []))

                # Deduplicate and keep top 5
                top_features = sorted(top_features, key=lambda x: -x[2])[:5]

            # Fusion-level explanation
            fusion_explain = self.shap_explainer.explain_fusion(
                engine_scores, engine_weights,
            )

            # Generate narrative
            engine_scores_dict = {
                k.value: {"score": v.score, "confidence": v.confidence}
                for k, v in engine_scores.items()
            }
            mode_name = trading_mode.value.replace("_", " ").title()

            rationale = self.narrator.generate_explanation(
                company_symbol=company_symbol or company_id[:8],
                composite_score=composite_score,
                recommendation=recommendation,
                engine_scores=engine_scores_dict,
                top_features=top_features if top_features else None,
                zones=zones,
                trading_mode=mode_name,
            )

            # Score = average of engine confidences (symbolic)
            if engine_scores:
                avg_conf = sum(o.confidence for o in engine_scores.values()) / len(engine_scores)
                score = avg_conf * 100
            else:
                score = 50.0

            return self._make_output(
                company_id=company_id,
                score=score,
                confidence=0.9,
                components={
                    "engine_contributions": fusion_explain.get("engine_contributions", {}),
                    "top_features": [f[0] for f in top_features] if top_features else [],
                },
                metadata={
                    "rationale": rationale,
                    "top_features_detail": top_features,
                },
            )

        except Exception:
            logger.exception("Explainability failed for %s", company_id)
            return self._make_output(
                company_id=company_id,
                score=50.0,
                confidence=0.0,
                metadata={"rationale": "Explanation generation failed."},
            )

    def train(self, *args, **kwargs) -> TrainingResult:
        """Explainability engine does not train — it's a meta-engine."""
        return TrainingResult(
            engine_type=self.engine_type,
            model_version=self.model_version,
        )

    def get_feature_importance(self) -> dict[str, float]:
        """No features — this is a meta-engine."""
        return {}
