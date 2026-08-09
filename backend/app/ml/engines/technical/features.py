"""
QuantAlpha AI — Technical Feature Engineering
===============================================
Computes 35+ technical indicators from OHLCV data using pure
numpy/pandas vectorised operations (no TA-Lib dependency).
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.feature_pipeline import BaseFeatureSet

logger = logging.getLogger(__name__)

FEATURE_NAMES: list[str] = [
    # Trend (12)
    "sma_20", "sma_50", "sma_200",
    "ema_9", "ema_21", "ema_55",
    "macd_line", "macd_signal", "macd_histogram",
    "adx_14",
    "price_to_sma_20_ratio", "price_to_sma_50_ratio", "price_to_sma_200_ratio",
    # Momentum (6)
    "rsi_14",
    "stochastic_k", "stochastic_d",
    "williams_r",
    "cci_20",
    "roc_10",
    # Volatility (6)
    "bb_upper", "bb_lower",
    "bb_width", "bb_pct_b",
    "atr_14",
    "historical_volatility_20",
    # Volume (3)
    "obv",
    "volume_sma_20_ratio",
    "cmf_20",
    # Market context (1)
    "relative_strength_vs_index",
    # Normalised price (4)
    "return_1d", "return_5d", "return_20d",
    "log_volume",
]


def _ema(series: pd.Series, span: int) -> pd.Series:
    return series.ewm(span=span, adjust=False).mean()


def _sma(series: pd.Series, window: int) -> pd.Series:
    return series.rolling(window=window, min_periods=1).mean()


def _true_range(high: pd.Series, low: pd.Series, close: pd.Series) -> pd.Series:
    prev_close = close.shift(1)
    return pd.concat([
        (high - low),
        (high - prev_close).abs(),
        (low - prev_close).abs(),
    ], axis=1).max(axis=1)


class TechnicalFeatureSet(BaseFeatureSet):
    """
    Computes 35 technical indicators from OHLCV data.

    Expected ``raw_data`` keys
    --------------------------
    * ``prices`` — DataFrame with columns:
      open, high, low, close, volume (indexed or columned by trade_date).
    * ``market_index`` (optional) — DataFrame with close column for
      relative strength calculation.
    """

    @property
    def feature_names(self) -> list[str]:
        return FEATURE_NAMES

    def compute(
        self,
        raw_data: dict[str, pd.DataFrame],
        company_id: str,
        target_date: date,
    ) -> pd.DataFrame:
        prices = raw_data.get("prices")
        if prices is None or prices.empty:
            logger.warning("No price data for %s", company_id)
            return pd.DataFrame(columns=self.feature_names)

        df = prices.copy()
        o, h, l, c, v = df["open"], df["high"], df["low"], df["close"], df["volume"]

        # ── Trend Indicators ──────────────────────────────────────────
        df["sma_20"] = _sma(c, 20)
        df["sma_50"] = _sma(c, 50)
        df["sma_200"] = _sma(c, 200)
        df["ema_9"] = _ema(c, 9)
        df["ema_21"] = _ema(c, 21)
        df["ema_55"] = _ema(c, 55)

        # MACD
        ema_12 = _ema(c, 12)
        ema_26 = _ema(c, 26)
        df["macd_line"] = ema_12 - ema_26
        df["macd_signal"] = _ema(df["macd_line"], 9)
        df["macd_histogram"] = df["macd_line"] - df["macd_signal"]

        # ADX (simplified — uses DI+/DI- smoothed)
        df["adx_14"] = self._compute_adx(h, l, c, period=14)

        # Price-to-SMA ratios
        df["price_to_sma_20_ratio"] = c / df["sma_20"]
        df["price_to_sma_50_ratio"] = c / df["sma_50"]
        df["price_to_sma_200_ratio"] = c / df["sma_200"]

        # ── Momentum Indicators ───────────────────────────────────────
        df["rsi_14"] = self._compute_rsi(c, period=14)

        # Stochastic Oscillator
        low_14 = l.rolling(14, min_periods=1).min()
        high_14 = h.rolling(14, min_periods=1).max()
        df["stochastic_k"] = (c - low_14) / (high_14 - low_14 + 1e-10) * 100
        df["stochastic_d"] = df["stochastic_k"].rolling(3, min_periods=1).mean()

        # Williams %R
        df["williams_r"] = (high_14 - c) / (high_14 - low_14 + 1e-10) * -100

        # CCI
        typical_price = (h + l + c) / 3
        tp_sma = typical_price.rolling(20, min_periods=1).mean()
        tp_mad = typical_price.rolling(20, min_periods=1).apply(
            lambda x: np.abs(x - x.mean()).mean(), raw=True,
        )
        df["cci_20"] = (typical_price - tp_sma) / (0.015 * tp_mad + 1e-10)

        # Rate of Change
        df["roc_10"] = c.pct_change(periods=10) * 100

        # ── Volatility Indicators ─────────────────────────────────────
        bb_mid = _sma(c, 20)
        bb_std = c.rolling(20, min_periods=1).std()
        df["bb_upper"] = bb_mid + 2 * bb_std
        df["bb_lower"] = bb_mid - 2 * bb_std
        df["bb_width"] = (df["bb_upper"] - df["bb_lower"]) / (bb_mid + 1e-10)
        df["bb_pct_b"] = (c - df["bb_lower"]) / (df["bb_upper"] - df["bb_lower"] + 1e-10)

        tr = _true_range(h, l, c)
        df["atr_14"] = tr.rolling(14, min_periods=1).mean()

        log_returns = np.log(c / c.shift(1))
        df["historical_volatility_20"] = log_returns.rolling(20, min_periods=1).std() * np.sqrt(252)

        # ── Volume Indicators ─────────────────────────────────────────
        df["obv"] = (np.sign(c.diff()) * v).fillna(0).cumsum()
        vol_sma_20 = v.rolling(20, min_periods=1).mean()
        df["volume_sma_20_ratio"] = v / (vol_sma_20 + 1e-10)

        # Chaikin Money Flow (20-period)
        mfm = ((c - l) - (h - c)) / (h - l + 1e-10)
        mfv = mfm * v
        df["cmf_20"] = mfv.rolling(20, min_periods=1).sum() / (
            v.rolling(20, min_periods=1).sum() + 1e-10
        )

        # ── Market Context ────────────────────────────────────────────
        market = raw_data.get("market_index")
        if market is not None and not market.empty and "close" in market.columns:
            stock_ret = c.pct_change(20).fillna(0)
            index_ret = market["close"].pct_change(20).fillna(0)
            # Align lengths
            index_ret = index_ret.reindex(stock_ret.index, method="ffill").fillna(0)
            df["relative_strength_vs_index"] = stock_ret - index_ret
        else:
            df["relative_strength_vs_index"] = 0.0

        # ── Normalised Returns & Volume ───────────────────────────────
        df["return_1d"] = c.pct_change(1) * 100
        df["return_5d"] = c.pct_change(5) * 100
        df["return_20d"] = c.pct_change(20) * 100
        df["log_volume"] = np.log1p(v)

        # Select only feature columns and return
        result = df[self.feature_names].copy()
        result = result.replace([np.inf, -np.inf], np.nan)
        return result

    # ─── Private Helpers ──────────────────────────────────────────────

    @staticmethod
    def _compute_rsi(close: pd.Series, period: int = 14) -> pd.Series:
        """Relative Strength Index using exponential smoothing."""
        delta = close.diff()
        gain = delta.clip(lower=0)
        loss = (-delta).clip(lower=0)
        avg_gain = gain.ewm(alpha=1 / period, min_periods=period).mean()
        avg_loss = loss.ewm(alpha=1 / period, min_periods=period).mean()
        rs = avg_gain / (avg_loss + 1e-10)
        return 100 - (100 / (1 + rs))

    @staticmethod
    def _compute_adx(
        high: pd.Series, low: pd.Series, close: pd.Series, period: int = 14,
    ) -> pd.Series:
        """Average Directional Index (simplified)."""
        up_move = high.diff()
        down_move = -low.diff()

        plus_dm = np.where((up_move > down_move) & (up_move > 0), up_move, 0)
        minus_dm = np.where((down_move > up_move) & (down_move > 0), down_move, 0)

        tr = _true_range(high, low, close)
        atr = tr.rolling(period, min_periods=1).mean()

        plus_di = pd.Series(plus_dm, index=high.index).rolling(period, min_periods=1).mean()
        plus_di = (plus_di / (atr + 1e-10)) * 100
        minus_di = pd.Series(minus_dm, index=high.index).rolling(period, min_periods=1).mean()
        minus_di = (minus_di / (atr + 1e-10)) * 100

        dx = ((plus_di - minus_di).abs() / (plus_di + minus_di + 1e-10)) * 100
        adx = dx.rolling(period, min_periods=1).mean()
        return adx
