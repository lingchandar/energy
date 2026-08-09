"""
QuantAlpha AI — Macro Engine (STUB)
=====================================
Planned: HMM/clustering for market regime detection (Bull/Bear/Sideways/
HighVol/LowVol).  Macro indicator scoring using GDP, CPI, interest rates
surprise deltas, yield curve shape, and global risk sentiment.
"""
from app.ml.core.types import EngineType
from app.ml.engines._stub import StubEngine


class MacroEngine(StubEngine):
    _planned_description = (
        "HMM/clustering for market regime detection (Bull/Bear/Sideways/"
        "HighVol/LowVol). Macro indicator scoring using GDP, CPI, rates "
        "surprise deltas."
    )

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(engine_type=EngineType.MACRO, model_version=model_version)
