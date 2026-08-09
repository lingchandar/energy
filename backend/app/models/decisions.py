"""
QuantAlpha AI — Historical Decision Validation Models
======================================================
Core credibility module — every AI recommendation is logged and
tracked against its real-world outcome.

Audit/Versioning Strategy
--------------------------
We use a **snapshot-based versioning** pattern:

1. ``DecisionLog`` holds the *current state* of each tracked decision.
   Its ``version`` column increments on every update.

2. ``DecisionLogVersion`` is an **append-only** table that stores a
   full JSON snapshot of the DecisionLog *before each update*.

3. On every UPDATE to a DecisionLog row, the application layer:
   a. Inserts a new DecisionLogVersion row with the pre-update snapshot.
   b. Increments ``decision_log.version``.
   c. Applies the mutation.

This gives us:
* Point-in-time reconstruction: "What did this decision look like on
  day N?" → query version table.
* Tamper evidence: append-only history is harder to silently alter.
* Recalibration audit: when the Prediction Engine re-scores a past
  decision, the old state is preserved.

Why snapshot over field-level audit?
* The Ranking Engine needs *complete state* to recalculate accuracy
  metrics — field-level diffs require replay, snapshots don't.
* Simpler queries for the Explainable AI layer.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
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
    text,
)
from sqlalchemy.dialects.postgresql import ARRAY, JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin
from app.models.enums import DecisionChangeReason, DecisionStatus, TradingMode

if TYPE_CHECKING:
    from app.models.company import Company
    from app.models.engine import StockRecommendation


# ═══════════════════════════════════════════════════════════════════════════
# Decision Log (current state)
# ═══════════════════════════════════════════════════════════════════════════


class DecisionLog(TimestampMixin, Base):
    """
    Tracks every AI recommendation against its real-world outcome.

    Lifecycle: ACTIVE → TARGET_HIT / STOPLOSS_HIT / PARTIAL_TARGET /
    EXPIRED / MANUALLY_CLOSED.

    Key metrics for accuracy tracking:
    * ``actual_return_pct`` — realized P&L.
    * ``max_favorable_excursion`` (MFE) — best unrealized return during
      the holding period.  Indicates how close we got to the target.
    * ``max_adverse_excursion`` (MAE) — worst unrealized drawdown.
      Indicates stop-loss quality.

    Indexes
    -------
    * (company_id, signal_date) — "all decisions for stock X".
    * status — "all active decisions" for daily price-check jobs.
    * (trading_mode, status) — mode-specific accuracy dashboards.
    * signal_date DESC — recent decisions first.
    * actual_return_pct — performance leaderboard.
    """

    __tablename__ = "decision_logs"
    __table_args__ = (
        Index("ix_decision_logs_company_signal", "company_id", "signal_date"),
        Index("ix_decision_logs_status", "status"),
        Index("ix_decision_logs_mode_status", "trading_mode", "status"),
        Index(
            "ix_decision_logs_signal_date",
            "signal_date",
            postgresql_ops={"signal_date": "DESC"},
        ),
        Index("ix_decision_logs_return", "actual_return_pct"),
        {
            "comment": (
                "Tracks every AI recommendation against its real-world outcome. "
                "Core to product credibility and model recalibration."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    recommendation_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("stock_recommendations.id"), nullable=False,
    )
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    trading_mode: Mapped[TradingMode] = mapped_column(
        Enum(TradingMode, name="trading_mode_enum", create_constraint=False),
        nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, default=1, server_default="1", nullable=False)

    # --- Signal snapshot ---
    signal_date: Mapped[date] = mapped_column(Date, nullable=False)
    entry_price: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)
    predicted_target: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    predicted_stop_loss: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    predicted_return_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    confidence_at_signal: Mapped[Optional[float]] = mapped_column(Numeric(5, 2), nullable=True)
    composite_score_at_signal: Mapped[Optional[float]] = mapped_column(Numeric(5, 2), nullable=True)

    # --- Outcome ---
    status: Mapped[DecisionStatus] = mapped_column(
        Enum(DecisionStatus, name="decision_status_enum", create_constraint=False),
        nullable=False,
        default=DecisionStatus.ACTIVE,
        server_default="ACTIVE",
    )
    actual_exit_price: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    actual_exit_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    actual_return_pct: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)

    # --- Excursion analysis ---
    max_favorable_excursion: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)
    max_adverse_excursion: Mapped[Optional[float]] = mapped_column(Numeric(8, 4), nullable=True)
    days_held: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- Notes ---
    outcome_notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Relationships ---
    recommendation: Mapped[StockRecommendation] = relationship(
        "StockRecommendation", back_populates="decision_logs",
    )
    company: Mapped[Company] = relationship("Company", back_populates="decision_logs")
    versions: Mapped[list[DecisionLogVersion]] = relationship(
        "DecisionLogVersion", back_populates="decision_log",
        order_by="DecisionLogVersion.version.desc()",
        lazy="dynamic",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Decision Log Version (append-only audit trail)
# ═══════════════════════════════════════════════════════════════════════════


class DecisionLogVersion(Base):
    """
    Append-only audit trail for decision log state changes.

    Each row is a **complete snapshot** of the DecisionLog at a given
    version, stored as JSONB.  This supports:

    * Point-in-time reconstruction for accuracy dashboards.
    * Recalibration auditing (what changed and why).
    * Regulatory compliance (immutable history of all AI recommendations).

    ``changed_fields`` is a PostgreSQL TEXT[] array listing which
    columns were modified in this transition (e.g., ["status",
    "actual_exit_price", "actual_return_pct"]).

    ``change_reason`` classifies the mutation type for filtering:
    * PRICE_UPDATE — daily price check updated MFE/MAE.
    * STATUS_CHANGE — target/SL hit, expiry, manual close.
    * RECALIBRATION — model re-scored the decision.
    * MANUAL_OVERRIDE — analyst manually adjusted.

    Indexes
    -------
    * (decision_log_id, version) UNIQUE — ordered history per decision.
    * (decision_log_id, created_at DESC) — latest version lookup.
    * change_reason — filter by mutation type for auditing.
    """

    __tablename__ = "decision_log_versions"
    __table_args__ = (
        UniqueConstraint(
            "decision_log_id", "version",
            name="uq_decision_log_versions_log_ver",
        ),
        Index(
            "ix_dlv_log_created",
            "decision_log_id", "created_at",
            postgresql_ops={"created_at": "DESC"},
        ),
        Index("ix_dlv_change_reason", "change_reason"),
        {
            "comment": (
                "Append-only audit trail for decision log changes. "
                "Core to product credibility — stores full snapshots."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    decision_log_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("decision_logs.id"), nullable=False,
    )
    version: Mapped[int] = mapped_column(Integer, nullable=False)

    # --- Snapshot ---
    snapshot: Mapped[dict] = mapped_column(JSONB, nullable=False)
    changed_fields: Mapped[Optional[list[str]]] = mapped_column(
        ARRAY(String), nullable=True,
    )

    # --- Audit metadata ---
    change_reason: Mapped[Optional[DecisionChangeReason]] = mapped_column(
        Enum(DecisionChangeReason, name="decision_change_reason_enum", create_constraint=False),
        nullable=True,
    )
    changed_by: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        nullable=False,
    )

    # --- Relationships ---
    decision_log: Mapped[DecisionLog] = relationship(
        "DecisionLog", back_populates="versions",
    )
