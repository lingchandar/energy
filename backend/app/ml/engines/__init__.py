"""
QuantAlpha AI — Engine Registry
=================================
Imports all 9 specialist engines for convenient access.
"""

from app.ml.engines.fundamental import FundamentalEngine  # noqa: F401
from app.ml.engines.technical import TechnicalEngine  # noqa: F401
from app.ml.engines.cash_flow import CashFlowEngine  # noqa: F401
from app.ml.engines.sentiment import SentimentEngine  # noqa: F401
from app.ml.engines.macro import MacroEngine  # noqa: F401
from app.ml.engines.sector import SectorEngine  # noqa: F401
from app.ml.engines.risk import RiskEngine  # noqa: F401
from app.ml.engines.prediction import PredictionEngine  # noqa: F401
from app.ml.engines.explainability import ExplainabilityEngine  # noqa: F401
