"""
QuantAlpha AI — AI Engine Output Models
========================================
Stores the output of the 9 specialist AI engines and the fused
recommendation with actionable entry/exit zones.

Data flow
---------
1. Each of the 9 engines writes one ``EngineScore`` row per stock per day.
2. The Prediction & Ranking Engine fuses those scores (weighted by
   trading-mode relevance) into a ``StockRecommendation`` per mode.
3. The Explainable AI engine fills ``rationale_summary`` explaining
   the top contributing factors.
4. Every recommendation is then logged to ``DecisionLog`` for real-world
   outcome tracking (see decisions.py).

Partitioning
------------
``engine_scores`` is partitioned by ``score_date`` (monthly) because
the primary query pattern is date-bounded: "scores for all stocks
on date D" or "scores for stock X between date A and B".
"""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    CheckConstraint,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin
from app.models.enums import (
    EngineSignal,
    EngineType,
    Recommendation,
    TradingMode,
)

if TYPE_CHECKING:
    from app.models.company import Company
    from app.models.decisions import DecisionLog


# ═══════════════════════════════════════════════════════════════════════════
# Engine Score
# ═══════════════════════════════════════════════════════════════════════════


class EngineScore(Base):
    """
    Per-engine AI score (0–100) for a single stock on a single day.

    Each of the 9 specialist engines produces exactly one score per
    stock per day.  The ``components`` JSONB stores the sub-factor
    breakdown so the Explainable AI engine can surface "why":

        {
            "pe_ratio_score": 72,
            "roe_trend": 85,
            "debt_to_equity": 60,
            "overall_quality": "high"
        }

    Check constraints enforce domain validity:
    * ``score`` ∈ [0, 100]
    * ``confidence`` ∈ [0, 1]

    Indexes
    -------
    * (company_id, score_date, engine_type) UNIQUE — primary composite key.
    * (score_date, engine_type) — cross-stock ranking for a given engine.
    * (engine_type, score DESC) — "top 50 stocks by Fundamental engine".
    * score_date — partition pruning.
    """

    __tablename__ = "engine_scores"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "score_date", "engine_type",
            name="uq_engine_scores_company_date_engine",
        ),
        CheckConstraint("score >= 0 AND score <= 100", name="ck_engine_scores_score_range"),
        CheckConstraint("confidence >= 0 AND confidence <= 1", name="ck_engine_scores_confidence_range"),
        Index("ix_engine_scores_date_type", "score_date", "engine_type"),
        Index("ix_engine_scores_type_score", "engine_type", "score", postgresql_ops={"score": "DESC"}),
        Index("ix_engine_scores_date", "score_date"),
        {
            "comment": (
                "Per-engine AI scores (0-100) per stock per day. "
                "Partition by score_date (monthly range)."
            ),
            "postgresql_partition_by": "RANGE (score_date)",
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    score_date: Mapped[date] = mapped_column(Date, primary_key=True, nullable=False)
    engine_type: Mapped[EngineType] = mapped_column(
        Enum(EngineType, name="engine_type_enum", create_constraint=False),
        nullable=False,
    )

    # --- Score output ---
    score: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False)
    confidence: Mapped[Optional[float]] = mapped_column(Numeric(4, 3), nullable=True)
    signal: Mapped[Optional[EngineSignal]] = mapped_column(
        Enum(EngineSignal, name="engine_signal_enum", create_constraint=False),
        nullable=True,
    )

    # --- Explainability ---
    components: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Model provenance ---
    model_version: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    computed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="engine_scores")


# ═══════════════════════════════════════════════════════════════════════════
# Stock Recommendation (fused output)
# ═══════════════════════════════════════════════════════════════════════════


class StockRecommendation(TimestampMixin, Base):
    """
    Fused AI recommendation for a stock under a specific trading mode.

    The Prediction & Ranking Engine combines all 9 engine scores using
    mode-specific weights (e.g., Swing mode weights Technical higher,
    Long-Term weights Fundamental higher) into:
      * ``composite_score`` (0–100)
      * ``recommendation`` (STRONG_BUY → STRONG_SELL)
      * Actionable zones: entry range, stop-loss, 3 target prices.

    ``engine_weights`` stores the exact weighting used so the
    Explainable AI engine can reproduce the decision:
        {
            "FUNDAMENTAL": 0.25,
            "TECHNICAL": 0.15,
            "CASH_FLOW": 0.20,
            ...
        }

    ``is_active`` is set to False when a newer recommendation for the
    same (company, trading_mode) supersedes it, or when ``expires_at``
    is reached.

    Indexes
    -------
    * (company_id, recommendation_date, trading_mode) UNIQUE.
    * (trading_mode, recommendation_date DESC) — "latest swing picks".
    * (recommendation, trading_mode) — "all STRONG_BUY in swing mode".
    * composite_score DESC — global leaderboard.
    """

    __tablename__ = "stock_recommendations"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "recommendation_date", "trading_mode",
            name="uq_stock_recs_company_date_mode",
        ),
        CheckConstraint(
            "composite_score >= 0 AND composite_score <= 100",
            name="ck_stock_recs_composite_range",
        ),
        Index(
            "ix_stock_recs_mode_date",
            "trading_mode", "recommendation_date",
            postgresql_ops={"recommendation_date": "DESC"},
        ),
        Index("ix_stock_recs_rec_mode", "recommendation", "trading_mode"),
        Index("ix_stock_recs_score", "composite_score", postgresql_ops={"composite_score": "DESC"}),
        Index("ix_stock_recs_active", "is_active"),
        {
            "comment": (
                "Fused AI recommendations with entry/exit zones per "
                "trading mode (Swing / Position / Long-Term)."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    recommendation_date: Mapped[date] = mapped_column(Date, nullable=False)
    trading_mode: Mapped[TradingMode] = mapped_column(
        Enum(TradingMode, name="trading_mode_enum", create_constraint=False),
        nullable=False,
    )

    # --- Fused scores ---
    composite_score: Mapped[float] = mapped_column(Numeric(5, 2), nullable=False)
    confidence_pct: Mapped[Optional[float]] = mapped_column(Numeric(5, 2), nullable=True)
    recommendation: Mapped[Recommendation] = mapped_column(
        Enum(Recommendation, name="recommendation_enum", create_constraint=False),
        nullable=False,
    )

    # --- Actionable zones ---
    entry_price_low: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    entry_price_high: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    stop_loss: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    target_price_1: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    target_price_2: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    target_price_3: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    risk_reward_ratio: Mapped[Optional[float]] = mapped_column(Numeric(4, 2), nullable=True)
    expected_holding_days: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- Explainability ---
    rationale_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    engine_weights: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Provenance & lifecycle ---
    model_version: Mapped[Optional[str]] = mapped_column(String(30), nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    expires_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="stock_recommendations")
    decision_logs: Mapped[list[DecisionLog]] = relationship(
        "DecisionLog", back_populates="recommendation", lazy="dynamic",
    )
