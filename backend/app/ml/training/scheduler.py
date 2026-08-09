"""
QuantAlpha AI — Retraining Scheduler
======================================
Defines per-engine retraining schedules and determines when models
need to be retrained based on time elapsed, market events, or data
freshness.
"""

from __future__ import annotations

import logging
from datetime import date, datetime, timedelta
from typing import Optional

from app.ml.core.types import EngineType

logger = logging.getLogger(__name__)


# Retraining frequency in days
RETRAINING_SCHEDULE: dict[EngineType, int] = {
    EngineType.FUNDAMENTAL: 90,        # After quarterly results
    EngineType.CASH_FLOW: 90,          # After quarterly results
    EngineType.TECHNICAL: 7,           # Weekly (market dynamics shift fast)
    EngineType.SENTIMENT: 14,          # Bi-weekly
    EngineType.MACRO: 30,              # Monthly
    EngineType.SECTOR: 30,             # Monthly
    EngineType.RISK: 7,                # Weekly
    EngineType.PREDICTION: 30,         # Monthly (needs decision data)
    EngineType.EXPLAINABLE_AI: 0,      # Never (meta-engine)
}

# Indian quarterly results seasons (approximate month start)
QUARTERLY_RESULT_MONTHS: list[int] = [1, 4, 7, 10]  # Jan, Apr, Jul, Oct


class RetrainingScheduler:
    """
    Determines when engine models should be retrained.

    Considers both time-based schedules and event-driven triggers
    (e.g., quarterly results season for Fundamental engine).

    Usage::

        scheduler = RetrainingScheduler()
        if scheduler.should_retrain(EngineType.FUNDAMENTAL, last_trained):
            await trainer.train_engine(fundamental_engine, ...)
    """

    def __init__(
        self,
        schedule: Optional[dict[EngineType, int]] = None,
    ):
        self.schedule = schedule or RETRAINING_SCHEDULE

    def should_retrain(
        self,
        engine_type: EngineType,
        last_trained: Optional[datetime] = None,
    ) -> bool:
        """
        Check whether an engine needs retraining.

        Parameters
        ----------
        engine_type : EngineType
            The engine to check.
        last_trained : datetime, optional
            When the engine was last trained.  If None, always retrain.

        Returns
        -------
        bool
        """
        freq_days = self.schedule.get(engine_type, 0)

        # Never retrain
        if freq_days == 0:
            return False

        # Never been trained
        if last_trained is None:
            return True

        days_since = (datetime.utcnow() - last_trained).days

        # Time-based trigger
        if days_since >= freq_days:
            logger.info(
                "%s last trained %d days ago (threshold: %d), needs retraining",
                engine_type.value, days_since, freq_days,
            )
            return True

        # Event-based: quarterly results season
        if engine_type in (EngineType.FUNDAMENTAL, EngineType.CASH_FLOW):
            if self._is_quarterly_results_season():
                if days_since >= 30:  # At least 30 days since last training
                    logger.info(
                        "%s: quarterly results season detected, triggering retrain",
                        engine_type.value,
                    )
                    return True

        return False

    def get_next_training_date(
        self,
        engine_type: EngineType,
        last_trained: Optional[datetime] = None,
    ) -> Optional[date]:
        """
        Compute the next scheduled training date.

        Returns None for engines that don't retrain.
        """
        freq_days = self.schedule.get(engine_type, 0)
        if freq_days == 0:
            return None

        base = last_trained or datetime.utcnow()
        return (base + timedelta(days=freq_days)).date()

    def get_schedule_summary(self) -> dict[str, str]:
        """Human-readable schedule summary."""
        summary = {}
        for et, days in self.schedule.items():
            if days == 0:
                summary[et.value] = "Never (meta-engine)"
            elif days == 7:
                summary[et.value] = "Weekly"
            elif days == 14:
                summary[et.value] = "Bi-weekly"
            elif days == 30:
                summary[et.value] = "Monthly"
            elif days == 90:
                summary[et.value] = "Quarterly (after results season)"
            else:
                summary[et.value] = f"Every {days} days"
        return summary

    @staticmethod
    def _is_quarterly_results_season() -> bool:
        """Check if we're in a quarterly results reporting window."""
        now = datetime.utcnow()
        # Results typically come 2-8 weeks after quarter end
        for month in QUARTERLY_RESULT_MONTHS:
            season_start = now.replace(month=month, day=15)
            season_end = season_start + timedelta(days=45)
            if season_start <= now <= season_end:
                return True
        return False
