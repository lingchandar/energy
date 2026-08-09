"""
QuantAlpha AI — Cash Flow Engine (STUB)
=========================================
Planned: GBT ensemble on OCF/FCF ratios, cash conversion cycle,
capex efficiency, dividend sustainability, cash quality metrics.
Follows the same XGBoost+LightGBM+CatBoost pattern as the
Fundamental Engine but focused purely on cash flow health.
"""
from app.ml.core.types import EngineType
from app.ml.engines._stub import StubEngine


class CashFlowEngine(StubEngine):
    _planned_description = (
        "GBT ensemble on OCF/FCF ratios, cash conversion cycle, "
        "capex efficiency, dividend sustainability, cash quality metrics."
    )

    def __init__(self, model_version: str = "v0.1.0"):
        super().__init__(engine_type=EngineType.CASH_FLOW, model_version=model_version)
