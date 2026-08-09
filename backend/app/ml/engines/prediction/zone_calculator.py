"""
QuantAlpha AI — Entry/Exit Zone Calculator
============================================
ATR-based computation of entry zones, stop-loss, and target prices
adjusted by trading mode and signal strength.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

from app.ml.core.config import ZoneConfig
from app.ml.core.types import TradingMode

logger = logging.getLogger(__name__)


@dataclass
class ZoneResult:
    """Computed price zones for a recommendation."""
    entry_price_low: float
    entry_price_high: float
    stop_loss: float
    targets: list[float]
    risk_reward_ratio: float


class ZoneCalculator:
    """
    Computes actionable entry, stop-loss, and target price zones.

    The zone widths are ATR-based and adjusted by:
    * Trading mode (swing → tighter zones, long-term → wider).
    * Signal strength (higher confidence → tighter entry zone).

    Usage::

        calc = ZoneCalculator()
        zones = calc.compute_zones(
            current_price=2850.0,
            atr=45.0,
            trading_mode=TradingMode.POSITION,
            signal_strength=0.75,
        )
    """

    def __init__(self, config: ZoneConfig | None = None):
        self.config = config or ZoneConfig()

    def compute_zones(
        self,
        current_price: float,
        atr: float,
        trading_mode: TradingMode,
        signal_strength: float = 0.5,
    ) -> ZoneResult:
        """
        Compute entry zone, stop-loss, and target prices.

        Parameters
        ----------
        current_price : float
            Current market price (CMP).
        atr : float
            14-period Average True Range.
        trading_mode : TradingMode
            SWING / POSITION / LONG_TERM.
        signal_strength : float
            Model confidence in [0, 1].  Higher = tighter entry zone.

        Returns
        -------
        ZoneResult
        """
        entry_mid = current_price

        # Entry zone: wider when confidence is low
        entry_mult = self.config.entry_atr_multiplier[trading_mode]
        width_adj = 1 + (1 - signal_strength) * 0.5  # 1.0–1.5×
        half_width = atr * entry_mult * width_adj

        entry_low = round(entry_mid - half_width, 2)
        entry_high = round(entry_mid + half_width, 2)

        # Stop-loss: below entry by mode-specific ATR distance
        sl_mult = self.config.stop_loss_atr_multiplier[trading_mode]
        sl_distance = atr * sl_mult
        stop_loss = round(entry_mid - sl_distance, 2)

        # Target prices at increasing risk-reward ratios
        targets: list[float] = []
        for rr in self.config.target_rr_ratios:
            target = round(entry_mid + sl_distance * rr, 2)
            targets.append(target)

        # Risk-reward ratio (using first target)
        risk = entry_mid - stop_loss
        reward = targets[0] - entry_mid if targets else 0
        rr_ratio = round(reward / risk, 2) if risk > 0 else 0.0

        logger.debug(
            "Zones: entry=%.2f–%.2f, SL=%.2f, targets=%s, R:R=%.2f",
            entry_low, entry_high, stop_loss, targets, rr_ratio,
        )

        return ZoneResult(
            entry_price_low=entry_low,
            entry_price_high=entry_high,
            stop_loss=stop_loss,
            targets=targets,
            risk_reward_ratio=rr_ratio,
        )
