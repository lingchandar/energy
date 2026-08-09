"""
QuantAlpha AI — Fundamental Data Models
========================================
Normalized financial statement data for Indian listed companies.

Design rationale
----------------
* **FinancialPeriod** acts as a normalizing dimension so that
  IncomeStatement / BalanceSheet / CashFlowStatement rows never
  duplicate fiscal-year/quarter metadata.
* Each statement is 1-to-1 with a FinancialPeriod, enforced via
  a UNIQUE constraint on (company_id, period_id).
* **ShareholdingPattern** is date-based (quarter_end_date) rather
  than period-based because exchanges publish it on different
  calendars than financial results.
* **CorporateAction** uses a JSONB ``details`` column because
  different action types carry different structured data (e.g.,
  split ratio vs. dividend amount vs. bonus ratio).
"""

from __future__ import annotations

from datetime import date
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    SmallInteger,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import JSONB, UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin
from app.models.enums import CorporateActionType, PeriodType

if TYPE_CHECKING:
    from app.models.company import Company


# ═══════════════════════════════════════════════════════════════════════════
# Financial Period (dimension / reference table)
# ═══════════════════════════════════════════════════════════════════════════


class FinancialPeriod(Base):
    """
    Fiscal period reference shared by all financial statements.

    Quarter values: 1 (Apr-Jun), 2 (Jul-Sep), 3 (Oct-Dec), 4 (Jan-Mar)
    for Indian fiscal years.  ``quarter`` is NULL for annual periods.

    Indexes
    -------
    * (company_id, period_type, fiscal_year, quarter) UNIQUE — prevents
      duplicate filings.
    * (company_id, end_date) — for "latest N periods" queries used by
      the Fundamental AI engine.
    """

    __tablename__ = "financial_periods"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "period_type", "fiscal_year", "quarter",
            name="uq_fin_periods_company_type_year_qtr",
        ),
        Index("ix_fin_periods_company_end_date", "company_id", "end_date"),
        {"comment": "Fiscal period reference for all financial statements"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    period_type: Mapped[PeriodType] = mapped_column(
        Enum(PeriodType, name="period_type_enum", create_constraint=False),
        nullable=False,
    )
    fiscal_year: Mapped[int] = mapped_column(SmallInteger, nullable=False)
    quarter: Mapped[Optional[int]] = mapped_column(SmallInteger, nullable=True)
    start_date: Mapped[date] = mapped_column(Date, nullable=False)
    end_date: Mapped[date] = mapped_column(Date, nullable=False)
    is_audited: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")
    reporting_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="financial_periods")
    income_statement: Mapped[Optional[IncomeStatement]] = relationship(
        "IncomeStatement", back_populates="period", uselist=False,
    )
    balance_sheet: Mapped[Optional[BalanceSheet]] = relationship(
        "BalanceSheet", back_populates="period", uselist=False,
    )
    cash_flow_statement: Mapped[Optional[CashFlowStatement]] = relationship(
        "CashFlowStatement", back_populates="period", uselist=False,
    )


# ═══════════════════════════════════════════════════════════════════════════
# Income Statement
# ═══════════════════════════════════════════════════════════════════════════


class IncomeStatement(Base):
    """
    Quarterly and annual P&L data.

    All monetary columns use ``Numeric(16, 2)`` to handle values up to
    ₹99,99,99,99,99,99,999.99 (sufficient for Reliance-scale companies
    in INR lakhs or crores depending on data-source normalisation).
    """

    __tablename__ = "income_statements"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "period_id",
            name="uq_income_stmts_company_period",
        ),
        Index("ix_income_stmts_company_id", "company_id"),
        {"comment": "Quarterly and annual income statement (P&L) data"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    period_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("financial_periods.id"), nullable=False,
    )

    # --- Revenue & Costs ---
    revenue: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    cost_of_revenue: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    gross_profit: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Operating Expenses ---
    selling_general_admin: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    research_development: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_operating_expenses: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    total_operating_expenses: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Profitability ---
    operating_income: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    ebitda: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    ebit: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Non-operating ---
    interest_expense: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    interest_income: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_income: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Tax & Net Income ---
    profit_before_tax: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    tax_expense: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    net_income: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    minority_interest: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Per-share ---
    eps_basic: Mapped[Optional[float]] = mapped_column(Numeric(8, 2), nullable=True)
    eps_diluted: Mapped[Optional[float]] = mapped_column(Numeric(8, 2), nullable=True)
    shares_outstanding: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    dividend_per_share: Mapped[Optional[float]] = mapped_column(Numeric(8, 2), nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="income_statements")
    period: Mapped[FinancialPeriod] = relationship(
        "FinancialPeriod", back_populates="income_statement",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Balance Sheet
# ═══════════════════════════════════════════════════════════════════════════


class BalanceSheet(Base):
    """
    Quarterly and annual balance sheet data.

    Columns are grouped into Assets → Liabilities → Equity blocks
    mirroring standard Indian GAAP / Ind AS presentation.
    """

    __tablename__ = "balance_sheets"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "period_id",
            name="uq_balance_sheets_company_period",
        ),
        Index("ix_balance_sheets_company_id", "company_id"),
        {"comment": "Quarterly and annual balance sheet data"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    period_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("financial_periods.id"), nullable=False,
    )

    # ─── Assets ────────────────────────────────────────────────────────
    total_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # Current Assets
    current_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    cash_and_equivalents: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    short_term_investments: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    receivables: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    inventory: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_current_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # Non-current Assets
    non_current_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    property_plant_equipment: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    goodwill: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    intangible_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    long_term_investments: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_non_current_assets: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Liabilities ──────────────────────────────────────────────────
    total_liabilities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # Current Liabilities
    current_liabilities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    accounts_payable: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    short_term_debt: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    current_portion_lt_debt: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_current_liabilities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # Non-current Liabilities
    non_current_liabilities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    long_term_debt: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    deferred_tax: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_non_current_liabilities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Equity ───────────────────────────────────────────────────────
    total_equity: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    share_capital: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    reserves_surplus: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    retained_earnings: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    minority_interest: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Derived / Computed ───────────────────────────────────────────
    total_debt: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    net_debt: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    book_value_per_share: Mapped[Optional[float]] = mapped_column(Numeric(8, 2), nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="balance_sheets")
    period: Mapped[FinancialPeriod] = relationship(
        "FinancialPeriod", back_populates="balance_sheet",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Cash Flow Statement
# ═══════════════════════════════════════════════════════════════════════════


class CashFlowStatement(Base):
    """
    Quarterly and annual cash flow statement.

    Structured into Operating → Investing → Financing sections.
    ``free_cash_flow`` = ``operating_cash_flow`` − ``capex`` (absolute).
    """

    __tablename__ = "cash_flow_statements"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "period_id",
            name="uq_cashflow_stmts_company_period",
        ),
        Index("ix_cashflow_stmts_company_id", "company_id"),
        {"comment": "Quarterly and annual cash flow statement data"},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    period_id: Mapped[int] = mapped_column(
        Integer, ForeignKey("financial_periods.id"), nullable=False,
    )

    # ─── Operating Activities ─────────────────────────────────────────
    operating_cash_flow: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    depreciation_amortization: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    stock_based_compensation: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    changes_in_working_capital: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_operating_activities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Investing Activities ─────────────────────────────────────────
    investing_cash_flow: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    capex: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    acquisitions: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    investment_purchases: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    investment_sales: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_investing_activities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Financing Activities ─────────────────────────────────────────
    financing_cash_flow: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    debt_issued: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    debt_repaid: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    equity_issued: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    dividends_paid: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    share_buyback: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    other_financing_activities: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # ─── Summary ──────────────────────────────────────────────────────
    free_cash_flow: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)
    net_change_in_cash: Mapped[Optional[float]] = mapped_column(Numeric(16, 2), nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="cash_flow_statements")
    period: Mapped[FinancialPeriod] = relationship(
        "FinancialPeriod", back_populates="cash_flow_statement",
    )


# ═══════════════════════════════════════════════════════════════════════════
# Shareholding Pattern
# ═══════════════════════════════════════════════════════════════════════════


class ShareholdingPattern(TimestampMixin, Base):
    """
    Quarterly shareholding pattern filed with NSE/BSE.

    Tracks promoter, FII, DII, public, and government holdings.
    ``promoter_pledge_pct`` is a critical risk signal used by the
    Risk AI engine.

    Indexes
    -------
    * (company_id, quarter_end_date) UNIQUE — one pattern per quarter.
    * quarter_end_date — for cross-sectional "who increased DII?" queries.
    """

    __tablename__ = "shareholding_patterns"
    __table_args__ = (
        UniqueConstraint(
            "company_id", "quarter_end_date",
            name="uq_shareholding_company_qtr",
        ),
        Index("ix_shareholding_quarter_end", "quarter_end_date"),
        {
            "comment": (
                "Quarterly shareholding pattern data filed with exchanges. "
                "Key input for the Risk AI engine (promoter pledge tracking)."
            ),
        },
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    quarter_end_date: Mapped[date] = mapped_column(Date, nullable=False)

    # --- Holding Percentages ---
    promoter_holding_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    promoter_pledge_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    fii_holding_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    dii_holding_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    mutual_fund_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    insurance_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    public_holding_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)
    government_holding_pct: Mapped[Optional[float]] = mapped_column(Numeric(6, 2), nullable=True)

    total_shares: Mapped[Optional[int]] = mapped_column(BigInteger, nullable=True)
    source: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="shareholding_patterns")


# ═══════════════════════════════════════════════════════════════════════════
# Corporate Action
# ═══════════════════════════════════════════════════════════════════════════


class CorporateAction(TimestampMixin, Base):
    """
    Corporate actions: dividends, stock splits, bonuses, buybacks, etc.

    The ``details`` JSONB column stores action-specific structured data:
      - Dividend: {"type": "interim", "amount": 5.0, "currency": "INR"}
      - Split: {"old_fv": 10, "new_fv": 2, "ratio": "1:5"}
      - Bonus: {"ratio": "1:1"}
      - Buyback: {"max_price": 1800, "shares_offered": 2000000}

    Indexes
    -------
    * (company_id, ex_date) — to adjust historical prices on ex-dates.
    * action_type — for filtering corporate events by type.
    """

    __tablename__ = "corporate_actions"
    __table_args__ = (
        Index("ix_corp_actions_company_ex_date", "company_id", "ex_date"),
        Index("ix_corp_actions_type", "action_type"),
        {"comment": "Corporate actions: dividends, splits, bonuses, buybacks, etc."},
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    action_type: Mapped[CorporateActionType] = mapped_column(
        Enum(CorporateActionType, name="corporate_action_type_enum", create_constraint=False),
        nullable=False,
    )
    ex_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    record_date: Mapped[Optional[date]] = mapped_column(Date, nullable=True)
    value: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    details: Mapped[Optional[dict]] = mapped_column(JSONB, nullable=True)

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="corporate_actions")
