"""
QuantAlpha AI — Sentiment Engine (STUB)
=========================================
Planned: FinBERT for news/filing classification (Positive/Neutral/Negative)
→ LLM for impact scoring (temporary vs structural, overreaction detection).
"""
from app.ml.core.types import EngineType
from app.ml.engines._stub import StubEngine


class SentimentEngine(StubEngine):
    _planned_description = (
        "FinBERT for news/filing classification → LLM for impact scoring "
        "(temporary vs structural, market overreaction detection)."
    )

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(engine_type=EngineType.SENTIMENT, model_version=model_version)
