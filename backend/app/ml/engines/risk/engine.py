"""
QuantAlpha AI — Risk Engine (STUB)
====================================
Planned: Multi-factor risk scoring — Value-at-Risk (VaR), beta,
volatility regime, max drawdown, promoter pledge ratio, liquidity risk
(delivery volume %), concentration risk, and event risk calendar.
"""
from app.ml.core.types import EngineType
from app.ml.engines._stub import StubEngine


class RiskEngine(StubEngine):
    _planned_description = (
        "Multi-factor risk scoring — VaR, beta, volatility regime, "
        "max drawdown, promoter pledge ratio, liquidity risk "
        "(delivery volume), concentration risk."
    )

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(engine_type=EngineType.RISK, model_version=model_version)
