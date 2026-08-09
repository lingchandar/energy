"""
QuantAlpha AI — SHAP Explainer
================================
Computes SHAP feature attributions for engine models to identify
which features drove the score.
"""

from __future__ import annotations

import logging
from typing import Any, Optional

import numpy as np
import pandas as pd

from app.ml.core.types import EngineOutput, EngineType

logger = logging.getLogger(__name__)

try:
    import shap
    SHAP_AVAILABLE = True
except ImportError:
    shap = None  # type: ignore[assignment]
    SHAP_AVAILABLE = False
    logger.warning("SHAP not installed. Using fallback feature importance.")


class ShapExplainer:
    """
    Computes SHAP values for engine model predictions.

    Falls back to model's built-in ``feature_importances_`` if SHAP
    is not available.

    Usage::

        explainer = ShapExplainer()
        result = explainer.explain_engine(
            model=xgb_model,
            features=feature_df,
            engine_type=EngineType.FUNDAMENTAL,
        )
        print(result["top_features"])
    """

    def explain_engine(
        self,
        model: Any,
        features: pd.DataFrame,
        engine_type: EngineType,
        top_n: int = 5,
    ) -> dict:
        """
        Explain a single engine's prediction.

        Parameters
        ----------
        model : Any
            Trained model (sklearn-compatible or PyTorch).
        features : pd.DataFrame
            Feature values for the prediction being explained.
        engine_type : EngineType
            Which engine this explanation is for.
        top_n : int
            Number of top contributing features to return.

        Returns
        -------
        dict
            Keys: shap_values, feature_names, top_features
            ``top_features`` is a list of (name, value, contribution) tuples.
        """
        feature_names = list(features.columns)

        if SHAP_AVAILABLE:
            try:
                return self._shap_explain(model, features, feature_names, top_n)
            except Exception:
                logger.warning(
                    "SHAP failed for %s, falling back", engine_type.value,
                )

        # Fallback: use built-in feature importances
        return self._fallback_explain(model, features, feature_names, top_n)

    def explain_fusion(
        self,
        engine_scores: dict[EngineType, EngineOutput],
        weights: dict[str, float],
    ) -> dict:
        """
        Explain the fusion result — which engines contributed most.

        Returns
        -------
        dict
            Keys: engine_contributions (dict of engine → contribution %).
        """
        contributions: dict[str, float] = {}
        total_contribution = 0.0

        for engine_type, output in engine_scores.items():
            w = weights.get(engine_type.value, 0)
            contribution = w * output.score
            contributions[engine_type.value] = contribution
            total_contribution += contribution

        # Normalise to percentages
        if total_contribution > 0:
            contributions = {
                k: round(v / total_contribution * 100, 1)
                for k, v in contributions.items()
            }

        # Sort by contribution
        contributions = dict(
            sorted(contributions.items(), key=lambda x: -x[1])
        )

        return {"engine_contributions": contributions}

    @staticmethod
    def _shap_explain(
        model: Any,
        features: pd.DataFrame,
        feature_names: list[str],
        top_n: int,
    ) -> dict:
        """SHAP-based explanation using TreeExplainer."""
        explainer = shap.TreeExplainer(model)
        shap_values = explainer.shap_values(features)

        # For multi-class, take the mean across classes
        if isinstance(shap_values, list):
            shap_values = np.mean(np.abs(np.array(shap_values)), axis=0)

        if shap_values.ndim > 1:
            importances = np.abs(shap_values).mean(axis=0)
        else:
            importances = np.abs(shap_values)

        # Top features
        top_idx = np.argsort(importances)[-top_n:][::-1]
        top_features = [
            (
                feature_names[i],
                float(features.iloc[0, i]) if len(features) > 0 else 0.0,
                float(importances[i]),
            )
            for i in top_idx
        ]

        return {
            "shap_values": shap_values.tolist() if hasattr(shap_values, "tolist") else shap_values,
            "feature_names": feature_names,
            "top_features": top_features,
        }

    @staticmethod
    def _fallback_explain(
        model: Any,
        features: pd.DataFrame,
        feature_names: list[str],
        top_n: int,
    ) -> dict:
        """Fallback using model's feature_importances_ attribute."""
        importances = np.zeros(len(feature_names))

        if hasattr(model, "feature_importances_"):
            importances = np.array(model.feature_importances_)
        elif hasattr(model, "coef_"):
            importances = np.abs(np.array(model.coef_)).flatten()

        top_idx = np.argsort(importances)[-top_n:][::-1]
        top_features = [
            (
                feature_names[i],
                float(features.iloc[0, i]) if len(features) > 0 else 0.0,
                float(importances[i]),
            )
            for i in top_idx
        ]

        return {
            "shap_values": None,
            "feature_names": feature_names,
            "top_features": top_features,
        }
