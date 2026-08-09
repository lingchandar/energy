"""
QuantAlpha AI — Model Registry
================================
Import all models here so Alembic and the app can discover them
via a single ``from app.models import *`` or ``from app.models import Base``.
"""

# Base & Mixins
from app.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin  # noqa: F401

# Enums (re-export for convenience)
from app.models.enums import (  # noqa: F401
    AlertType,
    CorporateActionType,
    DecisionChangeReason,
    DecisionStatus,
    EconomicImpact,
    EngineSignal,
    EngineType,
    Exchange,
    InstrumentType,
    IntradayInterval,
    MarketCapCategory,
    PeriodType,
    Recommendation,
    SentimentLabel,
    SubscriptionTier,
    TradingMode,
    UserRole,
)

# Core
from app.models.company import Company, Industry, Sector  # noqa: F401

# Market Data
from app.models.market_data import StockPriceDaily, StockPriceIntraday  # noqa: F401

# Fundamentals
from app.models.fundamentals import (  # noqa: F401
    BalanceSheet,
    CashFlowStatement,
    CorporateAction,
    FinancialPeriod,
    IncomeStatement,
    ShareholdingPattern,
)

# News & Sentiment
from app.models.news import (  # noqa: F401
    EconomicEvent,
    ExchangeFiling,
    NewsArticle,
    NewsCompanyLink,
    NewsSentiment,
)

# Global Markets
from app.models.global_markets import GlobalInstrument, GlobalInstrumentPrice  # noqa: F401

# AI Engine
from app.models.engine import EngineScore, StockRecommendation  # noqa: F401

# Decision Validation
from app.models.decisions import DecisionLog, DecisionLogVersion  # noqa: F401

# Users & Features
from app.models.users import (  # noqa: F401
    Alert,
    Portfolio,
    PortfolioHolding,
    User,
    Watchlist,
    WatchlistItem,
)


__all__ = [
    # Base
    "Base",
    "TimestampMixin",
    "UUIDPrimaryKeyMixin",
    # Core
    "Sector",
    "Industry",
    "Company",
    # Market Data
    "StockPriceDaily",
    "StockPriceIntraday",
    # Fundamentals
    "FinancialPeriod",
    "IncomeStatement",
    "BalanceSheet",
    "CashFlowStatement",
    "ShareholdingPattern",
    "CorporateAction",
    # News & Sentiment
    "NewsArticle",
    "NewsCompanyLink",
    "NewsSentiment",
    "ExchangeFiling",
    "EconomicEvent",
    # Global Markets
    "GlobalInstrument",
    "GlobalInstrumentPrice",
    # AI Engine
    "EngineScore",
    "StockRecommendation",
    # Decision Validation
    "DecisionLog",
    "DecisionLogVersion",
    # Users & Features
    "User",
    "Watchlist",
    "WatchlistItem",
    "Portfolio",
    "PortfolioHolding",
    "Alert",
]
