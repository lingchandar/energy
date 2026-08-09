"""
QuantAlpha AI — Database Enums
==============================
Central enum definitions used across all SQLAlchemy models.
Each Python enum mirrors a PostgreSQL ENUM type created via SQLAlchemy.
"""

import enum


# ---------------------------------------------------------------------------
# Market & Company
# ---------------------------------------------------------------------------

class MarketCapCategory(str, enum.Enum):
    """BSE/NSE market-cap classification."""
    LARGE = "LARGE"
    MID = "MID"
    SMALL = "SMALL"
    MICRO = "MICRO"


class Exchange(str, enum.Enum):
    NSE = "NSE"
    BSE = "BSE"
    BOTH = "BOTH"


class IntradayInterval(str, enum.Enum):
    ONE_MIN = "1m"
    FIVE_MIN = "5m"
    FIFTEEN_MIN = "15m"
    THIRTY_MIN = "30m"
    ONE_HOUR = "1h"


# ---------------------------------------------------------------------------
# Fundamentals
# ---------------------------------------------------------------------------

class PeriodType(str, enum.Enum):
    QUARTERLY = "QUARTERLY"
    ANNUAL = "ANNUAL"


class CorporateActionType(str, enum.Enum):
    DIVIDEND = "DIVIDEND"
    SPLIT = "SPLIT"
    BONUS = "BONUS"
    RIGHTS = "RIGHTS"
    BUYBACK = "BUYBACK"
    MERGER = "MERGER"
    DELISTING = "DELISTING"


# ---------------------------------------------------------------------------
# News & Sentiment
# ---------------------------------------------------------------------------

class SentimentLabel(str, enum.Enum):
    VERY_NEGATIVE = "VERY_NEGATIVE"
    NEGATIVE = "NEGATIVE"
    NEUTRAL = "NEUTRAL"
    POSITIVE = "POSITIVE"
    VERY_POSITIVE = "VERY_POSITIVE"


class EconomicImpact(str, enum.Enum):
    LOW = "LOW"
    MEDIUM = "MEDIUM"
    HIGH = "HIGH"
    CRITICAL = "CRITICAL"


# ---------------------------------------------------------------------------
# Global Markets
# ---------------------------------------------------------------------------

class InstrumentType(str, enum.Enum):
    INDEX = "INDEX"
    COMMODITY = "COMMODITY"
    FOREX = "FOREX"
    BOND = "BOND"
    VOLATILITY = "VOLATILITY"


# ---------------------------------------------------------------------------
# AI Engine
# ---------------------------------------------------------------------------

class EngineType(str, enum.Enum):
    """The 9 specialist AI engines."""
    FUNDAMENTAL = "FUNDAMENTAL"
    CASH_FLOW = "CASH_FLOW"
    TECHNICAL = "TECHNICAL"
    SENTIMENT = "SENTIMENT"
    MACRO = "MACRO"
    SECTOR = "SECTOR"
    RISK = "RISK"
    PREDICTION = "PREDICTION"
    EXPLAINABLE_AI = "EXPLAINABLE_AI"


class TradingMode(str, enum.Enum):
    """Three investment horizons the platform serves."""
    SWING = "SWING"            # 5-15 days
    POSITION = "POSITION"      # 1-6 months
    LONG_TERM = "LONG_TERM"    # 1-5 years


class EngineSignal(str, enum.Enum):
    BULLISH = "BULLISH"
    NEUTRAL = "NEUTRAL"
    BEARISH = "BEARISH"


class Recommendation(str, enum.Enum):
    STRONG_BUY = "STRONG_BUY"
    BUY = "BUY"
    HOLD = "HOLD"
    SELL = "SELL"
    STRONG_SELL = "STRONG_SELL"


# ---------------------------------------------------------------------------
# Decision Validation
# ---------------------------------------------------------------------------

class DecisionStatus(str, enum.Enum):
    ACTIVE = "ACTIVE"
    TARGET_HIT = "TARGET_HIT"
    STOPLOSS_HIT = "STOPLOSS_HIT"
    PARTIAL_TARGET = "PARTIAL_TARGET"
    EXPIRED = "EXPIRED"
    MANUALLY_CLOSED = "MANUALLY_CLOSED"


class DecisionChangeReason(str, enum.Enum):
    PRICE_UPDATE = "PRICE_UPDATE"
    STATUS_CHANGE = "STATUS_CHANGE"
    RECALIBRATION = "RECALIBRATION"
    MANUAL_OVERRIDE = "MANUAL_OVERRIDE"
    EXPIRY = "EXPIRY"


# ---------------------------------------------------------------------------
# Users
# ---------------------------------------------------------------------------

class UserRole(str, enum.Enum):
    USER = "USER"
    PREMIUM = "PREMIUM"
    ANALYST = "ANALYST"
    ADMIN = "ADMIN"


class SubscriptionTier(str, enum.Enum):
    FREE = "FREE"
    BASIC = "BASIC"
    PRO = "PRO"
    ENTERPRISE = "ENTERPRISE"


class AlertType(str, enum.Enum):
    PRICE = "PRICE"
    SCORE_CHANGE = "SCORE_CHANGE"
    NEW_RECOMMENDATION = "NEW_RECOMMENDATION"
    VOLUME_SPIKE = "VOLUME_SPIKE"
    NEWS = "NEWS"
    FILING = "FILING"
    CUSTOM = "CUSTOM"
