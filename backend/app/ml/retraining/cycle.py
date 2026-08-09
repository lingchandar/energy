"""
QuantAlpha AI — Weekly Retraining Cycle
==========================================
End-to-end weekly retraining orchestrator.

Runs after market close on the last trading day of the week.

Full pipeline:
1. Pull past week's new market data → append to training store.
2. Retrain Challenger on updated dataset.
3. Evaluate Champion vs Challenger on held-out validation window.
4. Promote if Challenger wins (with safety gates).
5. Log everything.

This module ties together:
- ChampionChallengerManager (train + compare)
- EvaluationHarness (metrics)
- PromotionDecider (gate logic)
- AuditLog (persistent records)
- RetrainingScheduler (per-engine cadence)
"""

from __future__ import annotations

import asyncio
import logging
import time
from datetime import date, datetime, timedelta
from typing import Callable, Optional

import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.types import EngineType, TradingMode
from app.ml.retraining.audit import AuditLog
from app.ml.retraining.challenger import ChampionChallengerManager
from app.ml.retraining.promotion import PromotionDecision, PromotionReport
from app.ml.training.scheduler import RetrainingScheduler

logger = logging.getLogger(__name__)


# Indian market holidays (approximate — in production, pull from NSE)
WEEKLY_RUN_DAY = 4  # Friday (0=Monday, 4=Friday)


class RetrainingCycle:
    """
    Weekly retraining orchestrator.

    Manages the cadence for all engines and coordinates the full
    champion/challenger workflow for each engine that's due.

    Usage::

        # In your scheduler (Celery beat, APScheduler, cron, etc.)
        cycle = RetrainingCycle(
            engines=engine_registry,
            champion_engines=current_production_engines,
            data_provider=my_data_provider,
        )

        # Every Friday after market close
        report = await cycle.run_weekly()

    Example crontab::

        # 4:30 PM IST every Friday (after NSE close at 3:30 PM)
        30 16 * * 5 python -m app.ml.retraining.run_weekly
    """

    def __init__(
        self,
        engines: dict[EngineType, Callable[[], BaseEngine]],
        champion_engines: dict[EngineType, Optional[BaseEngine]],
        data_provider: DataProvider,
        manager: Optional[ChampionChallengerManager] = None,
        scheduler: Optional[RetrainingScheduler] = None,
        audit: Optional[AuditLog] = None,
    ):
        """
        Parameters
        ----------
        engines : dict
            Factory functions for each engine type → fresh engine instance.
        champion_engines : dict
            Current production engine instances (or None if first run).
        data_provider : DataProvider
            Interface for loading training/validation data.
        """
        self.engine_factories = engines
        self.champion_engines = champion_engines
        self.data_provider = data_provider
        self.manager = manager or ChampionChallengerManager(audit=audit)
        self.scheduler = scheduler or RetrainingScheduler()
        self.audit = audit or AuditLog()

        # Track last training dates per engine
        self._last_trained: dict[EngineType, Optional[datetime]] = {
            et: None for et in engines
        }

    async def run_weekly(
        self,
        trading_mode: TradingMode = TradingMode.POSITION,
        force_engines: Optional[list[EngineType]] = None,
    ) -> dict[EngineType, PromotionReport]:
        """
        Execute the weekly retraining cycle for all eligible engines.

        Parameters
        ----------
        trading_mode : TradingMode
            Trading mode for retraining.
        force_engines : list[EngineType], optional
            Force-retrain specific engines regardless of schedule.

        Returns
        -------
        dict mapping EngineType → PromotionReport for each engine processed.
        """
        cycle_start = time.time()
        today = date.today()

        logger.info(
            "════════════════════════════════════════════════════════════\n"
            "  WEEKLY RETRAINING CYCLE — %s — Mode: %s\n"
            "════════════════════════════════════════════════════════════",
            today.isoformat(), trading_mode.value,
        )

        # Step 1: Determine which engines need retraining
        engines_to_retrain = self._get_engines_due(force_engines)

        if not engines_to_retrain:
            logger.info("No engines due for retraining this week.")
            return {}

        logger.info(
            "Engines to retrain: %s",
            [et.value for et in engines_to_retrain],
        )

        # Step 2: Pull latest data
        logger.info("Step 1/4: Pulling latest market data...")
        new_data_count = await self.data_provider.append_latest_week()
        logger.info("Appended %d rows of new data to training store", new_data_count)

        # Step 3: Run champion/challenger for each engine
        reports: dict[EngineType, PromotionReport] = {}

        for engine_type in engines_to_retrain:
            try:
                report = await self._retrain_engine(
                    engine_type, trading_mode,
                )
                reports[engine_type] = report
                self._last_trained[engine_type] = datetime.utcnow()

            except Exception:
                logger.exception("FAILED to retrain %s", engine_type.value)
                continue

        # Summary
        duration = time.time() - cycle_start
        promoted = sum(
            1 for r in reports.values()
            if r.decision in (PromotionDecision.PROMOTE, PromotionDecision.NO_CHAMPION)
        )
        retained = sum(1 for r in reports.values() if r.decision == PromotionDecision.RETAIN)
        blocked = sum(1 for r in reports.values() if r.decision == PromotionDecision.BLOCK)

        logger.info(
            "════════════════════════════════════════════════════════════\n"
            "  CYCLE COMPLETE — %.1fs\n"
            "  Engines processed: %d\n"
            "  Promoted: %d | Retained: %d | Blocked: %d\n"
            "════════════════════════════════════════════════════════════",
            duration, len(reports), promoted, retained, blocked,
        )

        return reports

    async def _retrain_engine(
        self,
        engine_type: EngineType,
        trading_mode: TradingMode,
    ) -> PromotionReport:
        """
        Run the full champion/challenger cycle for a single engine.
        """
        logger.info("── Retraining %s ──", engine_type.value)

        # Create a fresh Challenger engine instance
        challenger_engine = self.engine_factories[engine_type]()

        # Get current Champion (may be None on first run)
        champion_engine = self.champion_engines.get(engine_type)

        # Load data
        training_data = await self.data_provider.get_training_data(
            engine_type, trading_mode,
        )
        validation_data = await self.data_provider.get_validation_data(
            engine_type, trading_mode,
        )
        validation_actuals = await self.data_provider.get_validation_actuals(
            engine_type, trading_mode,
        )

        # Generate Champion predictions on validation window
        champion_preds = None
        if champion_engine:
            champion_preds = await self._generate_champion_preds(
                champion_engine, validation_actuals, trading_mode,
            )

        # Historical live decisions (if available)
        past_live = await self.data_provider.get_live_decision_history(
            engine_type,
        )

        # Run the cycle
        report = await self.manager.run_cycle(
            engine=challenger_engine,
            champion_engine=champion_engine,
            training_data=training_data,
            validation_data=validation_data,
            validation_predictions_champion=champion_preds,
            validation_actuals=validation_actuals,
            trading_mode=trading_mode,
            past_live_decisions=past_live,
        )

        # Update champion registry if promoted
        if report.decision in (PromotionDecision.PROMOTE, PromotionDecision.NO_CHAMPION):
            self.champion_engines[engine_type] = challenger_engine

        return report

    async def _generate_champion_preds(
        self,
        engine: BaseEngine,
        actuals: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> pd.DataFrame:
        """Generate Champion's predictions for comparison."""
        predictions: list[dict] = []

        for _, row in actuals.iterrows():
            try:
                output = await engine.compute_score(
                    company_id=str(row["company_id"]),
                    target_date=pd.Timestamp(row["prediction_date"]).date(),
                    trading_mode=trading_mode,
                )
                predictions.append({
                    "company_id": row["company_id"],
                    "prediction_date": row["prediction_date"],
                    "predicted_score": output.score,
                    "predicted_confidence": output.confidence,
                    "recommendation": output.signal.value,
                })
            except Exception:
                pass

        return pd.DataFrame(predictions)

    def _get_engines_due(
        self,
        force: Optional[list[EngineType]] = None,
    ) -> list[EngineType]:
        """Determine which engines need retraining this week."""
        if force:
            return force

        due: list[EngineType] = []
        for engine_type in self.engine_factories:
            last = self._last_trained.get(engine_type)
            if self.scheduler.should_retrain(engine_type, last):
                due.append(engine_type)

        return due

    async def rollback(self, engine_type: EngineType) -> None:
        """
        Emergency rollback: restore the previous Champion.

        Reads the audit log to find the last archived Champion
        and promotes it back to Production.
        """
        history = self.audit.get_history(engine_type=engine_type.value, last_n=5)

        # Find the last promotion event
        for record in reversed(history):
            if record.get("decision") == "PROMOTE":
                old_champion_version = record.get("champion_version")
                if old_champion_version and old_champion_version != "none":
                    logger.warning(
                        "ROLLBACK: Restoring %s/%s to Production",
                        engine_type.value, old_champion_version,
                    )
                    self.manager.registry.transition_model_stage(
                        engine_type=engine_type,
                        version=old_champion_version,
                        stage="Production",
                    )
                    return

        logger.error(
            "ROLLBACK FAILED: No previous Champion found for %s",
            engine_type.value,
        )


class DataProvider:
    """
    Interface for providing data to the retraining cycle.

    Override this with your actual database/API implementation.
    """

    async def append_latest_week(self) -> int:
        """Pull the past week's new market data and append to store.
        Returns number of rows appended."""
        raise NotImplementedError

    async def get_training_data(
        self, engine_type: EngineType, trading_mode: TradingMode,
    ) -> pd.DataFrame:
        """Load the full training dataset for an engine."""
        raise NotImplementedError

    async def get_validation_data(
        self, engine_type: EngineType, trading_mode: TradingMode,
    ) -> pd.DataFrame:
        """Load the validation dataset (held-out, most recent window)."""
        raise NotImplementedError

    async def get_validation_actuals(
        self, engine_type: EngineType, trading_mode: TradingMode,
    ) -> pd.DataFrame:
        """Load actual outcomes for the validation window."""
        raise NotImplementedError

    async def get_live_decision_history(
        self, engine_type: EngineType,
    ) -> Optional[pd.DataFrame]:
        """Load the Historical Decision Validation log."""
        return None
