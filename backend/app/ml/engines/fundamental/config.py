"""
QuantAlpha AI — Fundamental Engine Configuration
==================================================
"""

from __future__ import annotations

from dataclasses import dataclass, field

from app.ml.core.types import TradingMode


@dataclass
class FundamentalEngineConfig:
    """Hyperparameters and settings for the Fundamental Engine."""

    # Model ensemble weights (must sum to 1.0)
    model_weights: dict[str, float] = field(default_factory=lambda: {
        "xgboost": 0.40,
        "lightgbm": 0.35,
        "catboost": 0.25,
    })

    # Forward-return horizon in trading days per mode (training target)
    target_horizons: dict[TradingMode, int] = field(default_factory=lambda: {
        TradingMode.SWING: 15,
        TradingMode.POSITION: 90,
        TradingMode.LONG_TERM: 252,
    })

    # Number of quintile buckets for classification target
    n_quintiles: int = 5

    # Minimum quarters of financial data required to score a company
    min_quarters_required: int = 4

    # Feature groups (for selective feature importance reporting)
    feature_groups: dict[str, list[str]] = field(default_factory=lambda: {
        "valuation": [
            "pe_ratio", "pb_ratio", "ps_ratio", "ev_ebitda",
            "peg_ratio", "dividend_yield", "earnings_yield",
        ],
        "profitability": [
            "roe", "roa", "roic", "gross_margin", "operating_margin",
            "net_margin", "ebitda_margin",
        ],
        "leverage": [
            "debt_to_equity", "debt_to_ebitda", "interest_coverage",
            "current_ratio", "quick_ratio",
        ],
        "efficiency": [
            "asset_turnover", "inventory_turnover", "receivable_days",
            "payable_days", "cash_conversion_cycle",
        ],
        "growth": [
            "revenue_growth_qoq", "revenue_growth_yoy",
            "eps_growth_qoq", "eps_growth_yoy",
            "profit_growth_qoq", "profit_growth_yoy",
            "operating_income_growth_yoy", "revenue_cagr_3y",
            "book_value_growth_yoy",
        ],
        "quality": [
            "earnings_quality", "accruals_ratio", "fcf_to_net_income",
            "piotroski_f_score", "altman_z_score",
        ],
        "shareholding": [
            "promoter_holding_pct", "promoter_pledge_pct",
            "fii_holding_pct", "dii_holding_pct",
            "promoter_holding_change_qoq",
            "fii_holding_change_qoq", "dii_holding_change_qoq",
        ],
    })

    @property
    def all_feature_names(self) -> list[str]:
        """Flattened list of all feature names across groups."""
        names: list[str] = []
        for group_features in self.feature_groups.values():
            names.extend(group_features)
        return names
