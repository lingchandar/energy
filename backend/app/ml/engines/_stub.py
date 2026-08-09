"""
QuantAlpha AI — Engine Stub Template
=======================================
Reusable stub for engines not yet fully implemented.
All stubs return neutral scores with zero confidence.
"""

from __future__ import annotations

import logging
from datetime import date

import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.types import EngineType, TradingMode, TrainingResult

logger = logging.getLogger(__name__)


class StubEngine(BaseEngine):
    """
    Base stub engine that returns neutral outputs.

    Subclass this and set ``engine_type`` and ``_planned_description``
    for each unimplemented engine.
    """

    _planned_description: str = "Stub engine — not yet implemented."

    async def compute_score(self, company_id, target_date, trading_mode):
        return self._make_output(
            company_id=company_id,
            score=50.0,
            confidence=0.0,
            components={"status": "stub", "planned": self._planned_description},
        )

    def train(self, training_data, validation_data, trading_mode):
        logger.info("Stub engine %s: train() is a no-op", self.engine_type.value)
        return TrainingResult(engine_type=self.engine_type, model_version=self.model_version)

    def get_feature_importance(self):
        return {}
