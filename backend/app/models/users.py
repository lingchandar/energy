"""
QuantAlpha AI — User, Watchlist, Portfolio & Alert Models
==========================================================
End-user facing entities: accounts, curated watchlists,
portfolio tracking, and configurable alerts.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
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

from app.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.models.enums import AlertType, SubscriptionTier, TradingMode, UserRole

if TYPE_CHECKING:
    from app.models.company import Company


# ═══════════════════════════════════════════════════════════════════════════
# User
# ═══════════════════════════════════════════════════════════════════════════


class User(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """
    Platform user with role-based access and subscription tiers.

    ``preferences`` JSONB stores UI settings, notification preferences,
    default trading mode, etc. without requiring schema migrations for
    every new preference:

        {
            "theme": "dark",
            "default_mode": "SWING",
            "notifications": {"email": true, "push": true, "sms": false},
            "dashboard_layout": "compact"
        }

    Indexes
    -------
    * email, username — UNIQUE for authentication.
    * (is_active, role) — admin queries for active users by role.
    """

    __tablename__ = "users"
    __table_args__ = (
        UniqueConstraint("email", name="uq_users_email"),
        UniqueConstraint("username", name="uq_users_username"),
        Index("ix_users_active_role", "is_active", "role"),
        {"comment": "Platform users with subscription and role management"},
    )

    email: Mapped[str] = mapped_column(String(255), nullable=False)
    username: Mapped[str] = mapped_column(String(50), nullable=False)
    password_hash: Mapped[str] = mapped_column(String(255), nullable=False)
    full_name: Mapped[Optional[str]] = mapped_column(String(200), nullable=True)

    role: Mapped[UserRole] = mapped_column(
        Enum(UserRole, name="user_role_enum", create_constraint=False),
        nullable=False,
        default=UserRole.USER,
        server_default="USER",
    )
    subscription_tier: Mapped[SubscriptionTier] = mapped_column(
        Enum(SubscriptionTier, name="subscription_tier_enum", create_constraint=False),
        nullable=False,
        default=SubscriptionTier.FREE,
        server_default="FREE",
    )

    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    is_email_verified: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    last_login_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    preferences: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Relationships ---
    watchlists: Mapped[list[Watchlist]] = relationship(
        "Watchlist", back_populates="user", lazy="selectin",
    )
    portfolios: Mapped[list[Portfolio]] = relationship(
        "Portfolio", back_populates="user", lazy="selectin",
    )
    alerts: Mapped[list[Alert]] = relationship(
        "Alert", back_populates="user", lazy="dynamic",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Watchlist
# ═══════════════════════════════════════════════════════════════════════════


class Watchlist(TimestampMixin, Base):
    """
    User-created watchlist, optionally scoped to a trading mode.

    ``trading_mode = NULL`` means the watchlist applies to all modes.
    ``is_default = True`` marks the user's primary watchlist.

    Indexes
    -------
    * (user_id, name) UNIQUE — prevent duplicate names per user.
    * user_id — list all watchlists for a user.
    """

    __tablename__ = "watchlists"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_watchlists_user_name"),
        Index("ix_watchlists_user", "user_id"),
        {"comment": "User-created stock watchlists, optionally mode-specific"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=False,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    trading_mode: Mapped[Optional[TradingMode]] = mapped_column(
        Enum(TradingMode, name="trading_mode_enum", create_constraint=False),
        nullable=True,
    )
    is_default: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")

    # --- Relationships ---
    user: Mapped[User] = relationship("User", back_populates="watchlists")
    items: Mapped[list[WatchlistItem]] = relationship(
        "WatchlistItem",
        back_populates="watchlist",
        lazy="selectin",
        cascade="all, delete-orphan",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Watchlist Item
# ═══════════════════════════════════════════════════════════════════════════


class WatchlistItem(Base):
    """
    A single stock in a watchlist.

    ``price_at_add`` snapshots the CMP when the user added it, allowing
    the UI to show "since added" performance.

    Indexes
    -------
    * (watchlist_id, company_id) UNIQUE — no duplicate stocks per list.
    * company_id — "which watchlists contain this stock?".
    """

    __tablename__ = "watchlist_items"
    __table_args__ = (
        UniqueConstraint(
            "watchlist_id", "company_id",
            name="uq_watchlist_items_list_company",
        ),
        Index("ix_watchlist_items_company", "company_id"),
        {"comment": "Individual stocks in a watchlist"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    watchlist_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("watchlists.id", ondelete="CASCADE"),
        nullable=False,
    )
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    added_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
    )
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    price_at_add: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)

    # --- Relationships ---
    watchlist: Mapped[Watchlist] = relationship("Watchlist", back_populates="items")
    company: Mapped[Company] = relationship("Company", back_populates="watchlist_items")


# ═══════════════════════════════════════════════════════════════════════════
# Portfolio
# ═══════════════════════════════════════════════════════════════════════════


class Portfolio(TimestampMixin, Base):
    """
    User portfolio for tracking stock positions.

    ``is_virtual = True`` → paper-trading portfolio (default).
    ``is_virtual = False`` → linked to a real brokerage account.

    ``initial_capital`` enables P&L-on-capital calculations.

    Indexes
    -------
    * (user_id, name) UNIQUE — prevent duplicate names per user.
    * user_id — list all portfolios for a user.
    """

    __tablename__ = "portfolios"
    __table_args__ = (
        UniqueConstraint("user_id", "name", name="uq_portfolios_user_name"),
        Index("ix_portfolios_user", "user_id"),
        {"comment": "User portfolios for tracking positions (virtual or real)"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=False,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_virtual: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    initial_capital: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Relationships ---
    user: Mapped[User] = relationship("User", back_populates="portfolios")
    holdings: Mapped[list[PortfolioHolding]] = relationship(
        "PortfolioHolding",
        back_populates="portfolio",
        lazy="selectin",
        cascade="all, delete-orphan",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Portfolio Holding
# ═══════════════════════════════════════════════════════════════════════════


class PortfolioHolding(TimestampMixin, Base):
    """
    Individual stock position within a portfolio.

    Both open (``sell_date = NULL``) and closed positions are stored,
    enabling historical P&L analysis.  ``realized_pnl`` is computed
    on close: ``(sell_price − avg_buy_price) × quantity``.

    Indexes
    -------
    * (portfolio_id, company_id) — lookup holdings for a portfolio/stock.
    * portfolio_id — list all holdings in a portfolio.
    """

    __tablename__ = "portfolio_holdings"
    __table_args__ = (
        Index("ix_portfolio_holdings_portfolio_company", "portfolio_id", "company_id"),
        Index("ix_portfolio_holdings_portfolio", "portfolio_id"),
        {"comment": "Individual stock positions within a portfolio"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    portfolio_id: Mapped[int] = mapped_column(
        Integer,
        ForeignKey("portfolios.id", ondelete="CASCADE"),
        nullable=False,
    )
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    quantity: Mapped[float] = mapped_column(Numeric(12, 4), nullable=False)
    avg_buy_price: Mapped[float] = mapped_column(Numeric(12, 2), nullable=False)
    buy_date: Mapped[date] = mapped_column(Date, nullable=False)
    sell_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    sell_price: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    realized_pnl: Mapped[Optional[float]] = mapped_column(Numeric(14, 2), nullable=True)
    notes: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Relationships ---
    portfolio: Mapped[Portfolio] = relationship("Portfolio", back_populates="holdings")
    company: Mapped[Company] = relationship("Company", back_populates="portfolio_holdings")


# ═══════════════════════════════════════════════════════════════════════════
# Alert
# ═══════════════════════════════════════════════════════════════════════════


class Alert(TimestampMixin, Base):
    """
    User-configurable alert for price, score, recommendation, or news events.

    ``condition`` JSONB defines flexible alert rules:
        Price alert:  {"operator": "<=", "value": 2400}
        Score alert:  {"engine": "FUNDAMENTAL", "threshold": 80, "direction": "above"}
        Volume alert: {"multiplier": 3.0, "vs": "20d_avg"}

    ``trigger_data`` JSONB captures what fired the alert for the UI:
        {"triggered_price": 2395, "previous_close": 2410}

    ``notification_channels`` is a TEXT[] array: ["email", "push", "sms"].

    Indexes
    -------
    * (user_id, is_active) — "my active alerts".
    * (company_id, alert_type) — alert-processing workers query by stock.
    * (is_active, is_triggered) — worker: "active, untriggered alerts".
    """

    __tablename__ = "alerts"
    __table_args__ = (
        Index("ix_alerts_user_active", "user_id", "is_active"),
        Index("ix_alerts_company_type", "company_id", "alert_type"),
        Index("ix_alerts_active_triggered", "is_active", "is_triggered"),
        {
            "comment": (
                "User-configured alerts for price, score changes, "
                "recommendations, volume spikes, news, filings."
            ),
        },
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    user_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("users.id"), nullable=False,
    )
    company_id: Mapped[Optional[str]] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=True,
    )
    alert_type: Mapped[AlertType] = mapped_column(
        Enum(AlertType, name="alert_type_enum", create_constraint=False),
        nullable=False,
    )
    condition: Mapped[dict] = mapped_column(JSONB, nullable=False)

    # --- Trigger state ---
    is_triggered: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    triggered_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )
    trigger_data: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Lifecycle ---
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    notification_channels: Mapped[Optional[list[str]]] = mapped_column(
        ARRAY(String), nullable=True,
    )

    # --- Relationships ---
    user: Mapped[User] = relationship("User", back_populates="alerts")
    company: Mapped[Optional[Company]] = relationship("Company", back_populates="alerts")
