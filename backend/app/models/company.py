"""
QuantAlpha AI — Company, Sector & Industry Models
===================================================
Master tables for NSE/BSE listed companies and their classification.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Optional
from uuid import uuid4

from sqlalchemy import (
    Boolean,
    Date,
    Enum,
    ForeignKey,
    Index,
    Integer,
    String,
    Text,
    UniqueConstraint,
    text,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin, UUIDPrimaryKeyMixin
from app.models.enums import Exchange, MarketCapCategory

if TYPE_CHECKING:
    from app.models.market_data import StockPriceDaily, StockPriceIntraday
    from app.models.fundamentals import (
        FinancialPeriod,
        IncomeStatement,
        BalanceSheet,
        CashFlowStatement,
        ShareholdingPattern,
        CorporateAction,
    )
    from app.models.news import ExchangeFiling, NewsCompanyLink, NewsSentiment
    from app.models.engine import EngineScore, StockRecommendation
    from app.models.decisions import DecisionLog
    from app.models.users import WatchlistItem, PortfolioHolding, Alert


class Sector(Base):
    """
    Top-level sector classification (e.g., IT, Pharmaceuticals, Banking).

    Used for sector-rotation analysis by the Sector AI engine and for
    grouping companies in the dashboard.
    """

    __tablename__ = "sectors"
    __table_args__ = (
        UniqueConstraint("name", name="uq_sectors_name"),
        {"comment": "Top-level sector classification for listed companies"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Relationships ---
    industries: Mapped[list[Industry]] = relationship(
        "Industry", back_populates="sector", lazy="selectin",
    )
    companies: Mapped[list[Company]] = relationship(
        "Company", back_populates="sector", lazy="dynamic",
    )


class Industry(Base):
    """
    Sub-sector industry classification (e.g., Private Banks, Generic Pharma).

    Each industry belongs to exactly one sector.
    """

    __tablename__ = "industries"
    __table_args__ = (
        UniqueConstraint("sector_id", "name", name="uq_industries_sector_name"),
        {"comment": "Industry sub-classification under a sector"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    sector_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("sectors.id"), nullable=False,
    )
    name: Mapped[str] = mapped_column(String(100), nullable=False)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)

    # --- Relationships ---
    sector: Mapped[Sector] = relationship("Sector", back_populates="industries")
    companies: Mapped[list[Company]] = relationship(
        "Company", back_populates="industry", lazy="dynamic",
    )


class Company(UUIDPrimaryKeyMixin, TimestampMixin, Base):
    """
    Master record for an NSE/BSE listed company.

    This is the central entity that almost every other table references.
    The ``metadata_extra`` JSONB column stores rarely-queried but useful
    attributes (website, registrar, face value, etc.) without schema bloat.
    """

    __tablename__ = "companies"
    __table_args__ = (
        UniqueConstraint("symbol", name="uq_companies_symbol"),
        UniqueConstraint("isin", name="uq_companies_isin"),
        Index("ix_companies_sector_id", "sector_id"),
        Index("ix_companies_industry_id", "industry_id"),
        Index("ix_companies_is_active", "is_active"),
        Index("ix_companies_market_cap", "market_cap_category"),
        {
            "comment": (
                "Master table for NSE/BSE listed companies. Central entity "
                "referenced by market data, fundamentals, engine scores, etc."
            ),
        },
    )

    # --- Core identifiers ---
    symbol: Mapped[str] = mapped_column(String(20), nullable=False)
    bse_code: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    isin: Mapped[str] = mapped_column(String(12), nullable=False)
    name: Mapped[str] = mapped_column(String(255), nullable=False)

    # --- Classification ---
    sector_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("sectors.id"), nullable=True,
    )
    industry_id: Mapped[Optional[int]] = mapped_column(
        Integer, ForeignKey("industries.id"), nullable=True,
    )
    market_cap_category: Mapped[Optional[MarketCapCategory]] = mapped_column(
        Enum(MarketCapCategory, name="market_cap_category_enum", create_constraint=False),
        nullable=True,
    )

    # --- Status ---
    exchange: Mapped[Exchange] = mapped_column(
        Enum(Exchange, name="exchange_enum", create_constraint=False),
        nullable=False,
        server_default="BOTH",
    )
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    listed_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)

    # --- Flexible metadata ---
    metadata_extra: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Relationships (low-cardinality → selectin, high-cardinality → dynamic) ---
    sector: Mapped[Optional[Sector]] = relationship("Sector", back_populates="companies")
    industry: Mapped[Optional[Industry]] = relationship("Industry", back_populates="companies")

    # Time-series / high-volume → lazy="dynamic" for pagination
    stock_prices_daily: Mapped[list[StockPriceDaily]] = relationship(
        "StockPriceDaily", back_populates="company", lazy="dynamic",
    )
    stock_prices_intraday: Mapped[list[StockPriceIntraday]] = relationship(
        "StockPriceIntraday", back_populates="company", lazy="dynamic",
    )
    financial_periods: Mapped[list[FinancialPeriod]] = relationship(
        "FinancialPeriod", back_populates="company", lazy="dynamic",
    )
    income_statements: Mapped[list[IncomeStatement]] = relationship(
        "IncomeStatement", back_populates="company", lazy="dynamic",
    )
    balance_sheets: Mapped[list[BalanceSheet]] = relationship(
        "BalanceSheet", back_populates="company", lazy="dynamic",
    )
    cash_flow_statements: Mapped[list[CashFlowStatement]] = relationship(
        "CashFlowStatement", back_populates="company", lazy="dynamic",
    )
    shareholding_patterns: Mapped[list[ShareholdingPattern]] = relationship(
        "ShareholdingPattern", back_populates="company", lazy="dynamic",
    )
    corporate_actions: Mapped[list[CorporateAction]] = relationship(
        "CorporateAction", back_populates="company", lazy="dynamic",
    )
    engine_scores: Mapped[list[EngineScore]] = relationship(
        "EngineScore", back_populates="company", lazy="dynamic",
    )
    stock_recommendations: Mapped[list[StockRecommendation]] = relationship(
        "StockRecommendation", back_populates="company", lazy="dynamic",
    )
    decision_logs: Mapped[list[DecisionLog]] = relationship(
        "DecisionLog", back_populates="company", lazy="dynamic",
    )
    exchange_filings: Mapped[list[ExchangeFiling]] = relationship(
        "ExchangeFiling", back_populates="company", lazy="dynamic",
    )
    news_links: Mapped[list[NewsCompanyLink]] = relationship(
        "NewsCompanyLink", back_populates="company", lazy="dynamic",
    )
    watchlist_items: Mapped[list[WatchlistItem]] = relationship(
        "WatchlistItem", back_populates="company", lazy="dynamic",
    )
    portfolio_holdings: Mapped[list[PortfolioHolding]] = relationship(
        "PortfolioHolding", back_populates="company", lazy="dynamic",
    )
    alerts: Mapped[list[Alert]] = relationship(
        "Alert", back_populates="company", lazy="dynamic",
    )
