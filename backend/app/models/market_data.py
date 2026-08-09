"""
QuantAlpha AI — Market Data Models (OHLCV)
===========================================
Time-series price data for Indian equities.

Both tables use PostgreSQL range partitioning by date for query
performance on the most common access patterns:
  - "Give me prices for stock X between date A and B"
  - "Give me all stock prices on date D"

Partitioning Strategy
---------------------
* ``stock_prices_daily``  → RANGE partition by ``trade_date``  (monthly)
* ``stock_prices_intraday`` → RANGE partition by ``timestamp`` (weekly)

Partitions must be created via Alembic migrations or a cron job, e.g.:
    CREATE TABLE stock_prices_daily_2025_01 PARTITION OF stock_prices_daily
        FOR VALUES FROM ('2025-01-01') TO ('2025-02-01');
"""

from __future__ import annotations

from datetime import date, datetime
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
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base
from app.models.enums import IntradayInterval

if TYPE_CHECKING:
    from app.models.company import Company


class StockPriceDaily(Base):
    """
    Daily OHLCV data for a listed stock.

    This is the highest-volume table in the system.  A single year for
    ~5 000 NSE stocks ≈ 1.25 M rows; 20 years ≈ 25 M rows.  Monthly
    range partitioning on ``trade_date`` keeps individual partition
    sizes manageable and enables fast date-range pruning.

    Indexes
    -------
    * ``(company_id, trade_date)`` UNIQUE — primary lookup for a
      single stock's history.
    * ``trade_date`` — enables efficient "all stocks on date D" scans
      (cross-sectional analysis by the Ranking Engine).
    * ``(company_id, trade_date DESC)`` — latest-price lookups without
      a full index scan.
    """

    __tablename__ = "stock_prices_daily"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "trade_date",
            name="uq_stock_prices_daily_company_date",
        ),
        Index("ix_spd_trade_date", "trade_date"),
        Index("ix_spd_company_date_desc", "company_id", "trade_date", postgresql_ops={"trade_date": "DESC"}),
        {
            "comment": (
                "Daily OHLCV price data. Partition by trade_date "
                "(monthly range) for time-series query efficiency."
            ),
            "postgresql_partition_by": "RANGE (trade_date)",
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    trade_date: Mapped[date] = mapped_column(Date, primary_key=True, nullable=False)

    # --- OHLCV ---
    open: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    high: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    low: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    close: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    adj_close: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # --- Delivery / turnover (NSE-specific) ---
    delivery_volume: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    delivery_pct: Mapped[Optional[float]] = mapped_column(Numeric(5, 2), nullable=True)
    turnover: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    vwap: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    trades_count: Mapped[Optional[int]] = mapped_column(Integer, nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="stock_prices_daily")


class StockPriceIntraday(Base):
    """
    Intraday candle data at various intervals (1m → 1h).

    Partitioned weekly by ``timestamp`` because intraday data grows
    ~250× faster than daily data (one row per stock per candle per
    market-hours minute).

    Indexes
    -------
    * ``(company_id, timestamp, interval)`` UNIQUE — prevents duplicate
      candles and is the primary query key.
    * ``timestamp`` — for partition pruning and cross-stock analysis.
    """

    __tablename__ = "stock_prices_intraday"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "timestamp", "interval",
            name="uq_stock_prices_intraday_company_ts_interval",
        ),
        Index("ix_spi_timestamp", "timestamp"),
        {
            "comment": (
                "Intraday candle data (1m to 1h intervals). Partition by "
                "timestamp (weekly range) due to high volume."
            ),
            "postgresql_partition_by": "RANGE (timestamp)",
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    timestamp: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), primary_key=True, nullable=False,
    )
    interval: Mapped[IntradayInterval] = mapped_column(
        Enum(IntradayInterval, name="intraday_interval_enum", create_constraint=False),
        nullable=False,
    )

    # --- OHLCV ---
    open: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    high: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    low: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    close: Mapped[Optional[float]] = mapped_column(Numeric(12, 2), nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="stock_prices_intraday")
