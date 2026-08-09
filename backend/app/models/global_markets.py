"""
QuantAlpha AI — Global Market Data Models
==========================================
Unified instrument/price schema for indices, commodities, forex,
bonds, and volatility indices.

Design rationale
----------------
Rather than creating five separate tables (one per asset class), we
use a single **GlobalInstrument** master + **GlobalInstrumentPrice**
time-series pair.  The ``instrument_type`` enum discriminates asset
classes, while the ``value`` column on prices covers non-OHLCV data
like bond yields and volatility index levels.

This keeps the Macro AI engine's queries simple:
    SELECT * FROM global_instrument_prices
    WHERE instrument_id IN (SELECT id FROM global_instruments
                            WHERE instrument_type = 'BOND')
    AND trade_date BETWEEN ...
"""

from __future__ import annotations

from datetime import date
from typing import Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin
from app.models.enums import InstrumentType


class GlobalInstrument(TimestampMixin, Base):
    """
    Master record for a global market instrument.

    Examples
    --------
    * Index: ^GSPC (S&P 500), ^NSEI (Nifty 50)
    * Commodity: GC=F (Gold Futures), CL=F (Crude Oil)
    * Forex: USD/INR, EUR/USD
    * Bond: US10Y (US 10-Year Treasury), IN10Y
    * Volatility: ^VIX, ^INDIAVIX

    The ``metadata_extra`` JSONB stores instrument-specific attributes
    (contract size, lot size, tenor for bonds, etc.).
    """

    __tablename__ = "global_instruments"
    __table_args__ = (
        UniqueConstraint("symbol", name="uq_global_instruments_symbol"),
        Index("ix_global_instr_type", "instrument_type"),
        Index("ix_global_instr_type_country", "instrument_type", "country"),
        {
            "comment": (
                "Master table for global indices, commodities, forex pairs, "
                "bonds, and volatility indices."
            ),
        },
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    symbol: Mapped[str] = mapped_column(String(30), nullable=False)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    instrument_type: Mapped[InstrumentType] = mapped_column(
        Enum(InstrumentType, name="instrument_type_enum", create_constraint=False),
        nullable=False,
    )
    country: Mapped[Optional[str]] = mapped_column(String(3), nullable=True)
    currency: Mapped[Optional[str]] = mapped_column(String(3), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    is_active: Mapped[bool] = mapped_column(Boolean, default=True, server_default="true")
    metadata_extra: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Relationships ---
    prices: Mapped[list[GlobalInstrumentPrice]] = relationship(
        "GlobalInstrumentPrice", back_populates="instrument", lazy="dynamic",
    )


class GlobalInstrumentPrice(Base):
    """
    Daily price/value data for global instruments.

    Uses ``Numeric(16, 6)`` — 6 decimal places cover forex precision
    (e.g., EUR/USD = 1.085432).  The ``value`` column stores non-OHLCV
    data like bond yields (2.4500%) or VIX levels (14.32).

    Partitioned by ``trade_date`` (monthly) for efficient date-range scans.

    Indexes
    -------
    * (instrument_id, trade_date) UNIQUE — primary access pattern.
    * trade_date — cross-instrument date scans for macro dashboard.
    """

    __tablename__ = "global_instrument_prices"
    __table_args__ = (
        UniqueConstraint(
            "instrument_id", "trade_date",
            name="uq_global_instr_prices_instr_date",
        ),
        Index("ix_global_instr_prices_date", "trade_date"),
        {
            "comment": (
                "Daily price data for global instruments. Partition by "
                "trade_date (monthly range)."
            ),
            "postgresql_partition_by": "RANGE (trade_date)",
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    instrument_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("global_instruments.id"), nullable=False,
    )
    trade_date: Mapped[date] = mapped_column(Date, primary_key=True, nullable=False)

    # --- OHLCV (nullable — bonds/vol indices may only have value) ---
    open: Mapped[Optional[float]] = mapped_column(Numeric(16, 6), nullable=True)
    high: Mapped[Optional[float]] = mapped_column(Numeric(16, 6), nullable=True)
    low: Mapped[Optional[float]] = mapped_column(Numeric(16, 6), nullable=True)
    close: Mapped[Optional[float]] = mapped_column(Numeric(16, 6), nullable=True)
    volume: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)

    # --- Non-OHLCV value (yields, vol levels) ---
    value: Mapped[Optional[float]] = mapped_column(Numeric(16, 6), nullable=True)

    # --- Relationships ---
    instrument: Mapped[GlobalInstrument] = relationship(
        "GlobalInstrument", back_populates="prices",
    )
