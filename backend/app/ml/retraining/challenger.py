"""
QuantAlpha AI — Champion/Challenger Manager
==============================================
Manages the lifecycle of Champion and Challenger models:
  - Training a Challenger from updated data
  - Evaluating both on the same validation window
  - Delegating the promotion decision
  - Archiving the old Champion and promoting the new one

MLflow stage tags:
  - Production  → current Champion (live, serving predictions)
  - Staging     → Challenger being evaluated
  - Archived    → demoted former Champions (never deleted — rollback)
"""

from __future__ import annotations

import logging
import time
import uuid
from datetime import datetime, date
from typing import Callable, Optional

import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.model_registry import ModelRegistry
from app.ml.core.types import EngineType, TradingMode, TrainingResult
from app.ml.retraining.audit import AuditLog, RetrainingCycleRecord
from app.ml.retraining.evaluation.harness import EvaluationHarness
from app.ml.retraining.evaluation.metrics import ModelMetrics
from app.ml.retraining.promotion import (
    PromotionConfig,
    PromotionDecider,
    PromotionDecision,
    PromotionReport,
)

logger = logging.getLogger(__name__)


class ChampionChallengerManager:
    """
    Orchestrates the champion/challenger model comparison workflow.

    The Champion is the currently-deployed production model.
    The Challenger is a newly-retrained model on updated data.
    The Champion is NEVER modified during evaluation — it continues
    serving live predictions throughout the process.

    Usage::

        manager = ChampionChallengerManager(
            registry=ModelRegistry(),
            harness=EvaluationHarness(),
        )

        result = await manager.run_cycle(
            engine=fundamental_engine,
            champion_engine=current_production_engine,
            data_loader=my_data_loader,
            validation_predictions_loader=my_pred_loader,
            validation_actuals_loader=my_actual_loader,
            trading_mode=TradingMode.POSITION,
        )

        if result.decision == PromotionDecision.PROMOTE:
            print(f"New Champion: {result.challenger_id}")
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        harness: Optional[EvaluationHarness] = None,
        decider: Optional[PromotionDecider] = None,
        audit: Optional[AuditLog] = None,
    ):
        self.registry = registry or ModelRegistry()
        self.harness = harness or EvaluationHarness()
        self.decider = decider or PromotionDecider()
        self.audit = audit or AuditLog()

    async def run_cycle(
        self,
        engine: BaseEngine,
        champion_engine: Optional[BaseEngine],
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        validation_predictions_champion: Optional[pd.DataFrame],
        validation_actuals: pd.DataFrame,
        trading_mode: TradingMode,
        past_live_decisions: Optional[pd.DataFrame] = None,
    ) -> PromotionReport:
        """
        Execute one full champion/challenger cycle.

        Steps
        -----
        1. Train the Challenger on the updated training data.
        2. Generate Challenger predictions on the validation window.
        3. Evaluate BOTH Champion and Challenger on the same window.
        4. Decide whether to promote.
        5. If promoted: archive old Champion, tag new Champion.
        6. Log everything to audit trail.

        Parameters
        ----------
        engine : BaseEngine
            Fresh engine instance to train as Challenger.
        champion_engine : BaseEngine or None
            Current production engine.  None if first deployment.
        training_data : pd.DataFrame
            Updated training data (including this week's new data).
        validation_data : pd.DataFrame
            Held-out validation set (same for both models).
        validation_predictions_champion : pd.DataFrame or None
            Champion's predictions on the validation window.
            Required columns: company_id, prediction_date,
            predicted_score, predicted_confidence, recommendation.
        validation_actuals : pd.DataFrame
            Actual outcomes for the validation window.
        trading_mode : TradingMode
            Current trading mode.
        past_live_decisions : pd.DataFrame, optional
            Historical Decision Validation log for live accuracy check.

        Returns
        -------
        PromotionReport
        """
        cycle_id = f"cycle_{datetime.utcnow().strftime('%Y%m%d_%H%M%S')}_{uuid.uuid4().hex[:8]}"
        start_time = time.time()

        logger.info(
            "═══ Retraining Cycle %s ═══ Engine: %s, Mode: %s",
            cycle_id, engine.engine_type.value, trading_mode.value,
        )

        try:
            # ── Step 1: Train Challenger ──────────────────────────────
            logger.info("Step 1: Training Challenger model...")
            challenger_version = f"v{datetime.utcnow().strftime('%Y%m%d.%H%M')}"
            engine.model_version = challenger_version

            training_result = engine.train(
                training_data, validation_data, trading_mode,
            )
            challenger_id = f"{engine.engine_type.value}_{challenger_version}"

            logger.info(
                "Challenger %s trained: %s",
                challenger_id,
                {k: f"{v:.4f}" for k, v in training_result.metrics.items()},
            )

            # ── Step 2: Generate Challenger predictions ───────────────
            logger.info("Step 2: Generating Challenger predictions on validation window...")
            challenger_predictions = await self._generate_predictions(
                engine, validation_actuals, trading_mode,
            )

            # ── Step 3: Evaluate both models ──────────────────────────
            logger.info("Step 3: Evaluating both models on same window...")

            challenger_metrics = self.harness.evaluate(
                model_id=challenger_id,
                model_version=challenger_version,
                predictions=challenger_predictions,
                actuals=validation_actuals,
                past_live_decisions=past_live_decisions,
            )

            champion_metrics: Optional[ModelMetrics] = None
            champion_id = "none"
            champion_version = "none"

            if champion_engine and validation_predictions_champion is not None:
                champion_id = f"{champion_engine.engine_type.value}_{champion_engine.model_version}"
                champion_version = champion_engine.model_version
                champion_metrics = self.harness.evaluate(
                    model_id=champion_id,
                    model_version=champion_version,
                    predictions=validation_predictions_champion,
                    actuals=validation_actuals,
                    past_live_decisions=past_live_decisions,
                )

            # ── Step 4: Promotion decision ────────────────────────────
            logger.info("Step 4: Making promotion decision...")
            report = self.decider.decide(champion_metrics, challenger_metrics)

            # ── Step 5: Execute promotion ─────────────────────────────
            if report.decision in (PromotionDecision.PROMOTE, PromotionDecision.NO_CHAMPION):
                logger.info("Step 5: PROMOTING Challenger %s to Production", challenger_id)
                self._execute_promotion(
                    engine_type=engine.engine_type,
                    old_champion_version=champion_version,
                    new_champion_version=challenger_version,
                )
            else:
                logger.info(
                    "Step 5: RETAINING Champion %s (decision: %s)",
                    champion_id, report.decision.value,
                )

            # ── Step 6: Audit log ─────────────────────────────────────
            duration = time.time() - start_time
            self._log_cycle(
                cycle_id=cycle_id,
                engine_type=engine.engine_type,
                trading_mode=trading_mode,
                training_data=training_data,
                validation_actuals=validation_actuals,
                champion_id=champion_id,
                champion_version=champion_version,
                challenger_id=challenger_id,
                challenger_version=challenger_version,
                champion_metrics=champion_metrics,
                challenger_metrics=challenger_metrics,
                report=report,
                duration=duration,
            )

            logger.info(
                "═══ Cycle %s complete: %s (%.1fs) ═══",
                cycle_id, report.decision.value, duration,
            )

            return report

        except Exception as e:
            logger.exception("Retraining cycle %s FAILED", cycle_id)
            # Log failure to audit
            self.audit.record_cycle(RetrainingCycleRecord(
                cycle_id=cycle_id,
                timestamp=datetime.utcnow(),
                engine_type=engine.engine_type.value,
                trading_mode=trading_mode.value,
                training_data_start="",
                training_data_end="",
                validation_window_start="",
                validation_window_end="",
                new_data_rows_appended=0,
                champion_id="unknown",
                champion_version="unknown",
                challenger_id="unknown",
                challenger_version="unknown",
                champion_metrics={},
                challenger_metrics={},
                promotion_report={},
                decision="FAILED",
                status="FAILED",
                error_message=str(e),
                duration_seconds=time.time() - start_time,
            ))
            raise

    async def _generate_predictions(
        self,
        engine: BaseEngine,
        actuals: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> pd.DataFrame:
        """
        Generate predictions for the validation window companies.

        Returns DataFrame with: company_id, prediction_date,
        predicted_score, predicted_confidence, recommendation.
        """
        predictions: list[dict] = []

        unique_dates = actuals["prediction_date"].unique()
        unique_companies = actuals["company_id"].unique()

        for target_date in unique_dates:
            date_companies = actuals[
                actuals["prediction_date"] == target_date
            ]["company_id"].unique()

            for company_id in date_companies:
                try:
                    output = await engine.compute_score(
                        company_id=str(company_id),
                        target_date=pd.Timestamp(target_date).date(),
                        trading_mode=trading_mode,
                    )
                    predictions.append({
                        "company_id": company_id,
                        "prediction_date": target_date,
                        "predicted_score": output.score,
                        "predicted_confidence": output.confidence,
                        "recommendation": output.signal.value,
                    })
                except Exception:
                    logger.debug("Prediction failed for %s on %s", company_id, target_date)

        return pd.DataFrame(predictions)

    def _execute_promotion(
        self,
        engine_type: EngineType,
        old_champion_version: str,
        new_champion_version: str,
    ) -> None:
        """
        Archive old Champion and promote Challenger.

        Uses MLflow stage tags:
        - Old Champion: Production → Archived
        - Challenger: Staging → Production
        """
        try:
            # Archive old champion (never delete)
            if old_champion_version != "none":
                self.registry.transition_model_stage(
                    engine_type=engine_type,
                    version=old_champion_version,
                    stage="Archived",
                )
                logger.info(
                    "Archived old Champion %s/%s",
                    engine_type.value, old_champion_version,
                )

            # Promote challenger
            self.registry.transition_model_stage(
                engine_type=engine_type,
                version=new_champion_version,
                stage="Production",
            )
            logger.info(
                "Promoted new Champion %s/%s to Production",
                engine_type.value, new_champion_version,
            )
        except Exception:
            logger.exception(
                "CRITICAL: Promotion execution failed for %s", engine_type.value,
            )
            raise

    def _log_cycle(
        self,
        cycle_id: str,
        engine_type: EngineType,
        trading_mode: TradingMode,
        training_data: pd.DataFrame,
        validation_actuals: pd.DataFrame,
        champion_id: str,
        champion_version: str,
        challenger_id: str,
        challenger_version: str,
        champion_metrics: Optional[ModelMetrics],
        challenger_metrics: ModelMetrics,
        report: PromotionReport,
        duration: float,
    ) -> None:
        """Persist the full cycle record to the audit log."""
        record = RetrainingCycleRecord(
            cycle_id=cycle_id,
            timestamp=datetime.utcnow(),
            engine_type=engine_type.value,
            trading_mode=trading_mode.value,
            training_data_start=str(training_data.index.min()) if hasattr(training_data.index, 'min') else "",
            training_data_end=str(training_data.index.max()) if hasattr(training_data.index, 'max') else "",
            validation_window_start=challenger_metrics.evaluation_window_start,
            validation_window_end=challenger_metrics.evaluation_window_end,
            new_data_rows_appended=0,  # Set by caller
            champion_id=champion_id,
            champion_version=champion_version,
            challenger_id=challenger_id,
            challenger_version=challenger_version,
            champion_metrics=champion_metrics.to_dict() if champion_metrics else {},
            challenger_metrics=challenger_metrics.to_dict(),
            promotion_report=report.to_dict(),
            decision=report.decision.value,
            duration_seconds=duration,
        )
        self.audit.record_cycle(record)
