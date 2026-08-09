"""
QuantAlpha AI — Base Engine Abstract Class
============================================
Every specialist engine inherits from ``BaseEngine`` and implements
its ``compute_score``, ``train``, and ``get_feature_importance`` methods.

This enforces a uniform interface so the Fusion Engine and Serving
layer can treat all engines identically.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.config import BULLISH_THRESHOLD, BEARISH_THRESHOLD
from app.ml.core.types import (
    EngineOutput,
    EngineSignal,
    EngineType,
    TradingMode,
    TrainingResult,
)

logger = logging.getLogger(__name__)


class BaseEngine(ABC):
    """
    Abstract base class for all QuantAlpha specialist AI engines.

    Subclasses must implement
    -------------------------
    * ``compute_score``         — score a single stock.
    * ``compute_scores_batch``  — score multiple stocks (can use default).
    * ``train``                 — train the engine's model(s).
    * ``get_feature_importance`` — return feature importance mapping.

    Shared behaviour
    ----------------
    * ``score_to_signal``  — maps score → BULLISH / NEUTRAL / BEARISH.
    * ``_validate_score``  — sanity-checks score bounds.
    * ``_make_output``     — convenience factory for ``EngineOutput``.
    """

    engine_type: EngineType
    model_version: str = "v0.1.0"

    def __init__(self, engine_type: EngineType, model_version: str = "v0.1.0"):
        self.engine_type = engine_type
        self.model_version = model_version
        self._is_trained = False
        logger.info(
            "Initialised %s engine (version=%s)",
            engine_type.value, model_version,
        )

    # ─── Abstract Interface ───────────────────────────────────────────

    @abstractmethod
    async def compute_score(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
    ) -> EngineOutput:
        """
        Compute the engine score for a single company on a given date.

        Parameters
        ----------
        company_id : str
            UUID of the company.
        target_date : date
            The date to score (uses data available up to this date).
        trading_mode : TradingMode
            SWING / POSITION / LONG_TERM — engines may adjust behaviour.

        Returns
        -------
        EngineOutput
            Score in [0, 100] with confidence and component breakdown.
        """
        ...

    async def compute_scores_batch(
        self,
        company_ids: list[str],
        target_date: date,
        trading_mode: TradingMode,
    ) -> list[EngineOutput]:
        """
        Score multiple companies.  Default implementation calls
        ``compute_score`` sequentially; engines with vectorised inference
        should override this for performance.
        """
        results = []
        for cid in company_ids:
            try:
                output = await self.compute_score(cid, target_date, trading_mode)
                results.append(output)
            except Exception:
                logger.exception("Failed to score company %s", cid)
                # Return a neutral fallback so the pipeline doesn't crash
                results.append(self._make_fallback_output(cid))
        return results

    @abstractmethod
    def train(
        self,
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> TrainingResult:
        """
        Train (or retrain) the engine's model(s).

        Uses walk-forward validation: training_data is strictly older
        than validation_data.  Never leak future data.

        Parameters
        ----------
        training_data : pd.DataFrame
            Feature matrix with target column(s).
        validation_data : pd.DataFrame
            Held-out validation set (temporally after training).
        trading_mode : TradingMode
            Mode affects target horizon and feature selection.

        Returns
        -------
        TrainingResult
            Metrics, model version, and artifact path.
        """
        ...

    @abstractmethod
    def get_feature_importance(self) -> dict[str, float]:
        """
        Return feature importance scores for the currently loaded model.

        Used by the Explainability engine to determine which features
        contributed most to a score.

        Returns
        -------
        dict[str, float]
            Mapping of feature_name → importance (higher = more important).
        """
        ...

    # ─── Shared Helpers ───────────────────────────────────────────────

    @staticmethod
    def score_to_signal(score: float) -> EngineSignal:
        """
        Map a 0-100 score to a categorical signal.

        * score ≥ 65 → BULLISH
        * score ≤ 35 → BEARISH
        * else       → NEUTRAL
        """
        if score >= BULLISH_THRESHOLD:
            return EngineSignal.BULLISH
        if score <= BEARISH_THRESHOLD:
            return EngineSignal.BEARISH
        return EngineSignal.NEUTRAL

    @staticmethod
    def _validate_score(score: float) -> float:
        """Clamp score to [0, 100] and warn if out of range."""
        if score < 0 or score > 100:
            logger.warning("Score %.2f out of range, clamping to [0, 100]", score)
        return float(np.clip(score, 0.0, 100.0))

    @staticmethod
    def _validate_confidence(confidence: float) -> float:
        """Clamp confidence to [0, 1]."""
        return float(np.clip(confidence, 0.0, 1.0))

    def _make_output(
        self,
        company_id: str,
        score: float,
        confidence: float,
        components: Optional[dict] = None,
        metadata: Optional[dict] = None,
    ) -> EngineOutput:
        """Convenience factory that validates and creates an EngineOutput."""
        validated_score = self._validate_score(score)
        validated_confidence = self._validate_confidence(confidence)
        return EngineOutput(
            company_id=company_id,
            engine_type=self.engine_type,
            score=validated_score,
            confidence=validated_confidence,
            signal=self.score_to_signal(validated_score),
            components=components or {},
            model_version=self.model_version,
            computed_at=datetime.utcnow(),
            metadata=metadata or {},
        )

    def _make_fallback_output(self, company_id: str) -> EngineOutput:
        """Neutral fallback output for when scoring fails."""
        return self._make_output(
            company_id=company_id,
            score=50.0,
            confidence=0.0,
            components={"error": "scoring_failed"},
            metadata={"fallback": True},
        )

    @property
    def is_trained(self) -> bool:
        """Whether the engine has a trained model loaded."""
        return self._is_trained

    def __repr__(self) -> str:
        return (
            f"<{self.__class__.__name__}("
            f"engine={self.engine_type.value}, "
            f"version={self.model_version}, "
            f"trained={self._is_trained})>"
        )
