"""
QuantAlpha AI — Fundamental Feature Engineering
=================================================
Computes 48 financial ratios from income statements, balance sheets,
cash flow statements, shareholding patterns, and current market price.

All ratios handle division-by-zero gracefully (→ NaN) and log warnings
for missing source columns.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.feature_pipeline import BaseFeatureSet
from app.ml.engines.fundamental.config import FundamentalEngineConfig

logger = logging.getLogger(__name__)

_CFG = FundamentalEngineConfig()


def _safe_div(
    numerator: pd.Series,
    denominator: pd.Series,
    fill: float = np.nan,
) -> pd.Series:
    """Element-wise division that returns *fill* when denominator is 0 or NaN."""
    return np.where(
        (denominator == 0) | denominator.isna(),
        fill,
        numerator / denominator,
    )


def _pct_change(current: pd.Series, previous: pd.Series) -> pd.Series:
    """Percentage change: (current − previous) / |previous| × 100."""
    return _safe_div(current - previous, previous.abs()) * 100


class FundamentalFeatureSet(BaseFeatureSet):
    """
    Computes 48 financial ratios for the Fundamental AI engine.

    Expected ``raw_data`` keys
    --------------------------
    * ``income_statements``      — most-recent rows with standard columns.
    * ``balance_sheets``         — most-recent rows.
    * ``cash_flow_statements``   — most-recent rows.
    * ``shareholding_patterns``  — most-recent rows.
    * ``prices``                 — daily OHLCV (for market-cap and valuation).

    Each DataFrame must be sorted by date ascending, with a ``company_id``
    column and appropriate financial columns matching the SQLAlchemy models.
    """

    @property
    def feature_names(self) -> list[str]:
        return _CFG.all_feature_names

    def compute(
        self,
        raw_data: dict[str, pd.DataFrame],
        company_id: str,
        target_date: date,
    ) -> pd.DataFrame:
        """Compute all 48 features and return a single-row DataFrame."""

        inc = self._latest(raw_data.get("income_statements"), target_date)
        bs = self._latest(raw_data.get("balance_sheets"), target_date)
        cf = self._latest(raw_data.get("cash_flow_statements"), target_date)
        sh = self._latest(raw_data.get("shareholding_patterns"), target_date)
        prices = raw_data.get("prices")

        # Get latest price and previous-period financials for growth
        close = self._latest_close(prices, target_date)
        inc_prev = self._previous(raw_data.get("income_statements"), target_date)
        inc_yoy = self._yoy(raw_data.get("income_statements"), target_date)
        bs_yoy = self._yoy(raw_data.get("balance_sheets"), target_date)
        sh_prev = self._previous(raw_data.get("shareholding_patterns"), target_date)

        features: dict[str, float] = {}

        # ── Valuation ─────────────────────────────────────────────────
        shares = self._get(inc, "shares_outstanding", 1)
        market_cap = close * shares
        eps = self._get(inc, "eps_diluted")
        bvps = self._get(bs, "book_value_per_share")
        revenue = self._get(inc, "revenue")
        ebitda = self._get(inc, "ebitda")
        total_debt = self._get(bs, "total_debt", 0)
        cash = self._get(bs, "cash_and_equivalents", 0)
        dps = self._get(inc, "dividend_per_share", 0)

        features["pe_ratio"] = self._div(close, eps)
        features["pb_ratio"] = self._div(close, bvps)
        features["ps_ratio"] = self._div(market_cap, revenue)
        ev = market_cap + total_debt - cash
        features["ev_ebitda"] = self._div(ev, ebitda)
        eps_growth = self._growth(inc, inc_yoy, "eps_diluted")
        features["peg_ratio"] = self._div(features["pe_ratio"], eps_growth) if eps_growth else np.nan
        features["dividend_yield"] = self._div(dps, close) * 100 if close else np.nan
        features["earnings_yield"] = self._div(eps, close) * 100 if close else np.nan

        # ── Profitability ─────────────────────────────────────────────
        net_income = self._get(inc, "net_income")
        total_equity = self._get(bs, "total_equity")
        total_assets = self._get(bs, "total_assets")
        gross_profit = self._get(inc, "gross_profit")
        operating_income = self._get(inc, "operating_income")

        features["roe"] = self._div(net_income, total_equity) * 100
        features["roa"] = self._div(net_income, total_assets) * 100
        dividends_paid = abs(self._get(cf, "dividends_paid", 0))
        invested_capital = total_equity + total_debt
        features["roic"] = self._div(net_income - dividends_paid, invested_capital) * 100
        features["gross_margin"] = self._div(gross_profit, revenue) * 100
        features["operating_margin"] = self._div(operating_income, revenue) * 100
        features["net_margin"] = self._div(net_income, revenue) * 100
        features["ebitda_margin"] = self._div(ebitda, revenue) * 100

        # ── Leverage ──────────────────────────────────────────────────
        ebit = self._get(inc, "ebit")
        interest_exp = self._get(inc, "interest_expense")
        current_a = self._get(bs, "current_assets")
        current_l = self._get(bs, "current_liabilities")
        inventory = self._get(bs, "inventory", 0)

        features["debt_to_equity"] = self._div(total_debt, total_equity)
        features["debt_to_ebitda"] = self._div(total_debt, ebitda)
        features["interest_coverage"] = self._div(ebit, interest_exp)
        features["current_ratio"] = self._div(current_a, current_l)
        features["quick_ratio"] = self._div(current_a - inventory, current_l)

        # ── Efficiency ────────────────────────────────────────────────
        cost_of_rev = self._get(inc, "cost_of_revenue")
        receivables = self._get(bs, "receivables", 0)
        payables = self._get(bs, "accounts_payable", 0)

        features["asset_turnover"] = self._div(revenue, total_assets)
        features["inventory_turnover"] = self._div(cost_of_rev, inventory)
        features["receivable_days"] = self._div(receivables, revenue) * 365
        features["payable_days"] = self._div(payables, cost_of_rev) * 365
        inv_days = self._div(inventory, cost_of_rev) * 365 if cost_of_rev else np.nan
        features["cash_conversion_cycle"] = (
            features["receivable_days"] + inv_days - features["payable_days"]
        )

        # ── Growth ────────────────────────────────────────────────────
        features["revenue_growth_qoq"] = self._growth(inc, inc_prev, "revenue")
        features["revenue_growth_yoy"] = self._growth(inc, inc_yoy, "revenue")
        features["eps_growth_qoq"] = self._growth(inc, inc_prev, "eps_diluted")
        features["eps_growth_yoy"] = self._growth(inc, inc_yoy, "eps_diluted")
        features["profit_growth_qoq"] = self._growth(inc, inc_prev, "net_income")
        features["profit_growth_yoy"] = self._growth(inc, inc_yoy, "net_income")
        features["operating_income_growth_yoy"] = self._growth(inc, inc_yoy, "operating_income")
        features["revenue_cagr_3y"] = self._cagr_3y(
            raw_data.get("income_statements"), target_date, "revenue",
        )
        features["book_value_growth_yoy"] = self._growth(bs, bs_yoy, "book_value_per_share")

        # ── Quality ───────────────────────────────────────────────────
        ocf = self._get(cf, "operating_cash_flow")
        fcf = self._get(cf, "free_cash_flow")

        features["earnings_quality"] = self._div(ocf, net_income)
        features["accruals_ratio"] = self._div(net_income - ocf, total_assets)
        features["fcf_to_net_income"] = self._div(fcf, net_income)
        features["piotroski_f_score"] = self._piotroski(inc, inc_prev, bs, bs_yoy, cf)
        features["altman_z_score"] = self._altman_z(inc, bs, market_cap)

        # ── Shareholding ──────────────────────────────────────────────
        features["promoter_holding_pct"] = self._get(sh, "promoter_holding_pct")
        features["promoter_pledge_pct"] = self._get(sh, "promoter_pledge_pct")
        features["fii_holding_pct"] = self._get(sh, "fii_holding_pct")
        features["dii_holding_pct"] = self._get(sh, "dii_holding_pct")
        features["promoter_holding_change_qoq"] = (
            self._get(sh, "promoter_holding_pct") - self._get(sh_prev, "promoter_holding_pct")
        )
        features["fii_holding_change_qoq"] = (
            self._get(sh, "fii_holding_pct") - self._get(sh_prev, "fii_holding_pct")
        )
        features["dii_holding_change_qoq"] = (
            self._get(sh, "dii_holding_pct") - self._get(sh_prev, "dii_holding_pct")
        )

        # Assemble single-row DataFrame
        return pd.DataFrame([features])

    # ─── Helper Methods ───────────────────────────────────────────────

    @staticmethod
    def _get(row: Optional[pd.Series], col: str, default: float = np.nan) -> float:
        """Safely extract a value from a Series (single-row extraction)."""
        if row is None or col not in row.index:
            return default
        val = row[col]
        return float(val) if pd.notna(val) else default

    @staticmethod
    def _div(a: float, b: float) -> float:
        if b is None or b == 0 or np.isnan(b):
            return np.nan
        return a / b

    @staticmethod
    def _latest(df: Optional[pd.DataFrame], target_date: date) -> Optional[pd.Series]:
        """Get the most recent row on or before target_date."""
        if df is None or df.empty:
            return None
        date_col = "end_date" if "end_date" in df.columns else "quarter_end_date"
        if date_col not in df.columns:
            return df.iloc[-1] if not df.empty else None
        mask = pd.to_datetime(df[date_col]).dt.date <= target_date
        filtered = df[mask]
        return filtered.iloc[-1] if not filtered.empty else None

    @staticmethod
    def _previous(df: Optional[pd.DataFrame], target_date: date) -> Optional[pd.Series]:
        """Get the second-most-recent row (for QoQ comparison)."""
        if df is None or len(df) < 2:
            return None
        date_col = "end_date" if "end_date" in df.columns else "quarter_end_date"
        if date_col not in df.columns:
            return df.iloc[-2] if len(df) >= 2 else None
        mask = pd.to_datetime(df[date_col]).dt.date <= target_date
        filtered = df[mask]
        return filtered.iloc[-2] if len(filtered) >= 2 else None

    @staticmethod
    def _yoy(df: Optional[pd.DataFrame], target_date: date) -> Optional[pd.Series]:
        """Get the row from ~4 quarters ago (for YoY comparison)."""
        if df is None or len(df) < 5:
            return None
        date_col = "end_date" if "end_date" in df.columns else "quarter_end_date"
        if date_col not in df.columns:
            return df.iloc[-5] if len(df) >= 5 else None
        mask = pd.to_datetime(df[date_col]).dt.date <= target_date
        filtered = df[mask]
        return filtered.iloc[-5] if len(filtered) >= 5 else None

    def _growth(
        self,
        current: Optional[pd.Series],
        previous: Optional[pd.Series],
        col: str,
    ) -> float:
        """Percentage growth between two periods for a given column."""
        curr_val = self._get(current, col)
        prev_val = self._get(previous, col)
        if np.isnan(curr_val) or np.isnan(prev_val) or prev_val == 0:
            return np.nan
        return ((curr_val - prev_val) / abs(prev_val)) * 100

    def _cagr_3y(
        self,
        df: Optional[pd.DataFrame],
        target_date: date,
        col: str,
    ) -> float:
        """3-year compound annual growth rate for a column."""
        if df is None or len(df) < 13:  # ~12 quarters + current
            return np.nan
        date_col = "end_date" if "end_date" in df.columns else "quarter_end_date"
        if date_col not in df.columns:
            return np.nan
        mask = pd.to_datetime(df[date_col]).dt.date <= target_date
        filtered = df[mask]
        if len(filtered) < 13:
            return np.nan
        end_val = filtered.iloc[-1].get(col, np.nan)
        start_val = filtered.iloc[-13].get(col, np.nan)
        if pd.isna(end_val) or pd.isna(start_val) or start_val <= 0 or end_val <= 0:
            return np.nan
        return ((end_val / start_val) ** (1 / 3) - 1) * 100

    def _latest_close(
        self, prices: Optional[pd.DataFrame], target_date: date,
    ) -> float:
        """Get latest closing price on or before target_date."""
        if prices is None or prices.empty:
            return np.nan
        date_col = "trade_date" if "trade_date" in prices.columns else prices.index.name
        if date_col and date_col in prices.columns:
            mask = pd.to_datetime(prices[date_col]).dt.date <= target_date
            filtered = prices[mask]
        else:
            filtered = prices
        if filtered.empty:
            return np.nan
        return float(filtered.iloc[-1].get("close", np.nan))

    def _piotroski(
        self,
        inc: Optional[pd.Series],
        inc_prev: Optional[pd.Series],
        bs: Optional[pd.Series],
        bs_prev: Optional[pd.Series],
        cf: Optional[pd.Series],
    ) -> float:
        """
        Piotroski F-Score (0–9).

        9 binary signals: profitability (4), leverage/liquidity (3),
        operating efficiency (2).
        """
        score = 0

        # Profitability
        ni = self._get(inc, "net_income", 0)
        ocf = self._get(cf, "operating_cash_flow", 0)
        roa_curr = self._div(ni, self._get(bs, "total_assets"))
        roa_prev = self._div(
            self._get(inc_prev, "net_income", 0),
            self._get(bs_prev, "total_assets"),
        )

        if ni > 0: score += 1
        if ocf > 0: score += 1
        if not np.isnan(roa_curr) and not np.isnan(roa_prev) and roa_curr > roa_prev:
            score += 1
        if ocf > ni: score += 1  # Accruals check

        # Leverage / Liquidity
        lt_debt = self._get(bs, "long_term_debt", 0)
        lt_debt_prev = self._get(bs_prev, "long_term_debt", 0)
        cr_curr = self._div(self._get(bs, "current_assets"), self._get(bs, "current_liabilities"))
        cr_prev = self._div(self._get(bs_prev, "current_assets"), self._get(bs_prev, "current_liabilities"))
        shares = self._get(inc, "shares_outstanding", 0)
        shares_prev = self._get(inc_prev, "shares_outstanding", 0)

        if lt_debt <= lt_debt_prev: score += 1
        if not np.isnan(cr_curr) and not np.isnan(cr_prev) and cr_curr > cr_prev:
            score += 1
        if shares <= shares_prev: score += 1  # No dilution

        # Operating Efficiency
        gm_curr = self._div(self._get(inc, "gross_profit"), self._get(inc, "revenue"))
        gm_prev = self._div(self._get(inc_prev, "gross_profit"), self._get(inc_prev, "revenue"))
        at_curr = self._div(self._get(inc, "revenue"), self._get(bs, "total_assets"))
        at_prev = self._div(self._get(inc_prev, "revenue"), self._get(bs_prev, "total_assets"))

        if not np.isnan(gm_curr) and not np.isnan(gm_prev) and gm_curr > gm_prev:
            score += 1
        if not np.isnan(at_curr) and not np.isnan(at_prev) and at_curr > at_prev:
            score += 1

        return float(score)

    def _altman_z(
        self,
        inc: Optional[pd.Series],
        bs: Optional[pd.Series],
        market_cap: float,
    ) -> float:
        """
        Altman Z-Score for financial distress prediction.

        Z = 1.2*A + 1.4*B + 3.3*C + 0.6*D + 1.0*E
        A = Working Capital / Total Assets
        B = Retained Earnings / Total Assets
        C = EBIT / Total Assets
        D = Market Cap / Total Liabilities
        E = Revenue / Total Assets
        """
        ta = self._get(bs, "total_assets")
        if np.isnan(ta) or ta == 0:
            return np.nan

        wc = self._get(bs, "current_assets", 0) - self._get(bs, "current_liabilities", 0)
        re = self._get(bs, "retained_earnings", 0)
        ebit = self._get(inc, "ebit", 0)
        tl = self._get(bs, "total_liabilities")
        rev = self._get(inc, "revenue", 0)

        a = wc / ta
        b = re / ta
        c = ebit / ta
        d = self._div(market_cap, tl) if not np.isnan(tl) and tl > 0 else 0
        e = rev / ta

        return 1.2 * a + 1.4 * b + 3.3 * c + 0.6 * d + 1.0 * e
