"""
QuantAlpha AI — Evaluation Harness
=====================================
The safety mechanism that protects real money.

Runs a model through ALL evaluation metrics on the same validation
window and produces a complete ``ModelMetrics`` report.  Two reports
(Champion vs Challenger) are compared by the PromotionDecider.

Design principle: evaluate like a fund manager, not a data scientist.
- A model with 75% accuracy but 40% STRONG_BUY hit rate is REJECTED.
- A model with 60% accuracy but 85% STRONG_BUY hit rate is ACCEPTED.
- A model that collapses on volatile days is REJECTED regardless.
"""

from __future__ import annotations

import logging
from datetime import date
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.types import EngineType, TradingMode
from app.ml.retraining.evaluation.calibration import CalibrationAnalyzer
from app.ml.retraining.evaluation.metrics import (
    ModelMetrics,
    MetricResult,
    compute_calibration_error,
    compute_decision_quality,
    compute_directional_accuracy,
    compute_historical_decision_validation,
    compute_rank_metrics,
    compute_volatility_day_metrics,
)

logger = logging.getLogger(__name__)


class EvaluationHarness:
    """
    Evaluates a model's predictions against actual outcomes on a
    held-out validation window.

    Usage::

        harness = EvaluationHarness()

        champion_report = harness.evaluate(
            model_id="champion_v3.1",
            predictions=champion_preds_df,
            actuals=actual_outcomes_df,
        )

        challenger_report = harness.evaluate(
            model_id="challenger_v3.2",
            predictions=challenger_preds_df,
            actuals=actual_outcomes_df,
        )

        # Then pass both to PromotionDecider.decide()
    """

    def __init__(self, calibration_bins: int = 15):
        self.calibration_analyzer = CalibrationAnalyzer(n_bins=calibration_bins)

    def evaluate(
        self,
        model_id: str,
        model_version: str,
        predictions: pd.DataFrame,
        actuals: pd.DataFrame,
        past_live_decisions: Optional[pd.DataFrame] = None,
    ) -> ModelMetrics:
        """
        Run complete evaluation suite.

        Parameters
        ----------
        model_id : str
            Unique identifier for the model being evaluated.
        model_version : str
            Version string (e.g., "v3.2.1").
        predictions : pd.DataFrame
            Model predictions.  Required columns:
            - company_id: str
            - prediction_date: date
            - predicted_score: float [0-100]
            - predicted_confidence: float [0-1]
            - recommendation: str
        actuals : pd.DataFrame
            Realised outcomes.  Required columns:
            - company_id: str
            - prediction_date: date
            - actual_return_pct: float
            - daily_volatility: float (|daily return| or VIX)
        past_live_decisions : pd.DataFrame, optional
            Historical Decision Validation log.  Required columns:
            - predicted_score, predicted_confidence, actual_return_pct,
              recommendation, regime_at_prediction, was_profitable

        Returns
        -------
        ModelMetrics
            Complete evaluation report.
        """
        logger.info("Evaluating model %s (%s)...", model_id, model_version)

        # Merge predictions with actuals on (company_id, prediction_date)
        merged = predictions.merge(
            actuals,
            on=["company_id", "prediction_date"],
            how="inner",
            suffixes=("_pred", "_actual"),
        )

        if len(merged) < 10:
            logger.warning(
                "Only %d matched predictions — insufficient for evaluation",
                len(merged),
            )
            return ModelMetrics(
                model_id=model_id,
                model_version=model_version,
                evaluation_window_start=str(predictions["prediction_date"].min()),
                evaluation_window_end=str(predictions["prediction_date"].max()),
                n_predictions=len(merged),
            )

        scores = merged["predicted_score"]
        confidences = merged["predicted_confidence"]
        returns = merged["actual_return_pct"]

        all_metrics: list[MetricResult] = []

        # ── 1. Directional Accuracy ───────────────────────────────────
        dir_acc, dir_by_bucket = compute_directional_accuracy(
            scores, returns, neutral_band=5.0,
        )
        all_metrics.append(MetricResult(
            name="directional_accuracy",
            value=dir_acc,
            is_promotion_gate=True,
            details=dir_by_bucket,
        ))

        # ── 2. Calibration ────────────────────────────────────────────
        # Compute binary outcome: was the directional call correct?
        predicted_up = scores > 50
        actual_up = returns > 0
        hit = (predicted_up == actual_up).astype(float)

        cal_ece, cal_curve = compute_calibration_error(
            confidences, hit, n_bins=10,
        )
        all_metrics.append(MetricResult(
            name="calibration_error",
            value=cal_ece,
            higher_is_better=False,  # Lower ECE = better
            is_promotion_gate=True,
            details=cal_curve,
        ))

        # Deep calibration
        cal_report = self.calibration_analyzer.analyze(confidences, hit)

        # ── 3. Volatility-Day Performance ─────────────────────────────
        vol_metrics: dict = {}
        if "daily_volatility" in merged.columns:
            vol_metrics = compute_volatility_day_metrics(
                scores, returns, merged["daily_volatility"],
                vol_threshold_percentile=80.0,
            )
            all_metrics.append(MetricResult(
                name="vol_day_accuracy",
                value=vol_metrics.get("vol_day_accuracy", 0.0),
                is_promotion_gate=True,
                details=vol_metrics,
            ))

        # ── 4. Decision Quality ───────────────────────────────────────
        dq = compute_decision_quality(scores, returns)
        all_metrics.append(MetricResult(
            name="strong_buy_hit_rate",
            value=dq.get("strong_buy_hit_rate", 0.0),
            is_promotion_gate=True,
            details=dq,
        ))
        all_metrics.append(MetricResult(
            name="false_strong_buy_rate",
            value=dq.get("false_strong_buy_rate", 0.0),
            higher_is_better=False,  # Lower = better
            is_promotion_gate=True,
            details=dq,
        ))

        # ── 5. Rank Metrics ───────────────────────────────────────────
        rank = compute_rank_metrics(scores, returns)
        all_metrics.append(MetricResult(
            name="rank_ic",
            value=rank.get("rank_ic", 0.0),
            is_promotion_gate=True,
        ))
        all_metrics.append(MetricResult(
            name="long_short_spread",
            value=rank.get("long_short_spread", 0.0),
            is_promotion_gate=True,
        ))

        # ── 6. Historical Decision Validation ─────────────────────────
        hdv: dict = {}
        if past_live_decisions is not None and not past_live_decisions.empty:
            hdv = compute_historical_decision_validation(past_live_decisions)
            all_metrics.append(MetricResult(
                name="live_hit_rate",
                value=hdv.get("live_hit_rate", 0.0),
                details=hdv,
            ))

        # ── Assemble Report ───────────────────────────────────────────
        report = ModelMetrics(
            model_id=model_id,
            model_version=model_version,
            evaluation_window_start=str(merged["prediction_date"].min()),
            evaluation_window_end=str(merged["prediction_date"].max()),
            n_predictions=len(merged),
            directional_accuracy=dir_acc,
            directional_accuracy_by_bucket=dir_by_bucket,
            calibration_error=cal_ece,
            calibration_curve=cal_curve,
            vol_day_accuracy=vol_metrics.get("vol_day_accuracy", 0.0),
            vol_day_avg_score_delta=vol_metrics.get("vol_calm_accuracy_gap", 0.0),
            vol_day_count=vol_metrics.get("vol_day_count", 0),
            strong_buy_hit_rate=dq.get("strong_buy_hit_rate", 0.0),
            strong_sell_hit_rate=dq.get("strong_sell_hit_rate", 0.0),
            false_strong_buy_rate=dq.get("false_strong_buy_rate", 0.0),
            avg_return_top_decile=rank.get("avg_return_top_decile", 0.0),
            avg_return_bottom_decile=rank.get("avg_return_bottom_decile", 0.0),
            long_short_spread=rank.get("long_short_spread", 0.0),
            rank_ic=rank.get("rank_ic", 0.0),
            all_metrics=all_metrics,
        )

        logger.info(
            "Evaluation complete for %s: dir_acc=%.4f, ECE=%.4f, "
            "vol_acc=%.4f, rank_IC=%.4f, L/S_spread=%.4f",
            model_id, dir_acc, cal_ece,
            vol_metrics.get("vol_day_accuracy", 0),
            rank.get("rank_ic", 0),
            rank.get("long_short_spread", 0),
        )

        return report
