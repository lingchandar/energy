"""
QuantAlpha AI — Calibration Analysis
=======================================
Deeper calibration diagnostics beyond ECE.

When the model says "80% upward probability" for 100 stocks,
approximately 80 of them should actually go up.  If only 55 do,
the model is over-confident and will cause over-sized positions.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class CalibrationReport:
    """Full calibration analysis for one model."""

    ece: float = 1.0                            # Expected Calibration Error
    mce: float = 1.0                            # Maximum Calibration Error
    avg_confidence: float = 0.5                  # Mean predicted confidence
    avg_accuracy: float = 0.5                    # Mean actual accuracy
    overconfidence_ratio: float = 0.0            # % of bins where conf > acc
    underconfidence_ratio: float = 0.0           # % of bins where conf < acc
    brier_score: float = 1.0                     # Brier score (lower = better)
    calibration_curve: dict = field(default_factory=dict)
    is_well_calibrated: bool = False             # ECE < 0.05 AND MCE < 0.15


class CalibrationAnalyzer:
    """
    Analyses whether a model's confidence outputs are reliable.

    Usage::

        analyzer = CalibrationAnalyzer(n_bins=15)
        report = analyzer.analyze(
            confidences=model_confidences,
            outcomes=actual_binary_outcomes,
        )
        if report.overconfidence_ratio > 0.5:
            logger.warning("Model is dangerously over-confident!")
    """

    def __init__(self, n_bins: int = 15):
        self.n_bins = n_bins

    def analyze(
        self,
        confidences: pd.Series,
        outcomes: pd.Series,
    ) -> CalibrationReport:
        """
        Run full calibration analysis.

        Parameters
        ----------
        confidences : pd.Series
            Model's predicted probability of correct direction, in [0, 1].
        outcomes : pd.Series
            Binary: 1 = model's directional call was correct, 0 = wrong.

        Returns
        -------
        CalibrationReport
        """
        df = pd.DataFrame({
            "conf": confidences,
            "outcome": outcomes,
        }).dropna()

        if len(df) < 20:
            logger.warning("Too few samples (%d) for calibration analysis", len(df))
            return CalibrationReport()

        bins = np.linspace(0, 1, self.n_bins + 1)
        curve: dict[str, dict] = {}
        bin_gaps: list[float] = []
        overconf_count = 0
        underconf_count = 0
        non_empty_bins = 0

        for i in range(self.n_bins):
            mask = (df["conf"] >= bins[i]) & (df["conf"] < bins[i + 1])
            subset = df[mask]
            bin_label = f"{bins[i]:.2f}-{bins[i+1]:.2f}"

            if len(subset) == 0:
                curve[bin_label] = {
                    "avg_confidence": (bins[i] + bins[i + 1]) / 2,
                    "actual_accuracy": None,
                    "count": 0,
                    "gap": None,
                }
                continue

            avg_conf = float(subset["conf"].mean())
            actual_acc = float(subset["outcome"].mean())
            gap = avg_conf - actual_acc  # positive = overconfident

            curve[bin_label] = {
                "avg_confidence": round(avg_conf, 4),
                "actual_accuracy": round(actual_acc, 4),
                "count": len(subset),
                "gap": round(gap, 4),
            }

            bin_gaps.append(abs(gap))
            non_empty_bins += 1

            if gap > 0.02:    # Over-confident (conf > accuracy by >2pp)
                overconf_count += 1
            elif gap < -0.02:  # Under-confident
                underconf_count += 1

        # Aggregate metrics
        ece = float(np.mean(bin_gaps)) if bin_gaps else 1.0
        mce = float(np.max(bin_gaps)) if bin_gaps else 1.0

        # Brier score: mean squared difference between predicted prob
        # and actual outcome.  Perfect model = 0, random = 0.25.
        brier = float(((df["conf"] - df["outcome"]) ** 2).mean())

        report = CalibrationReport(
            ece=round(ece, 4),
            mce=round(mce, 4),
            avg_confidence=round(float(df["conf"].mean()), 4),
            avg_accuracy=round(float(df["outcome"].mean()), 4),
            overconfidence_ratio=round(
                overconf_count / max(non_empty_bins, 1), 4
            ),
            underconfidence_ratio=round(
                underconf_count / max(non_empty_bins, 1), 4
            ),
            brier_score=round(brier, 4),
            calibration_curve=curve,
            is_well_calibrated=(ece < 0.05 and mce < 0.15),
        )

        if report.overconfidence_ratio > 0.5:
            logger.warning(
                "Model is OVER-CONFIDENT: %.0f%% of bins show conf > accuracy. "
                "This leads to over-sized positions in real trading.",
                report.overconfidence_ratio * 100,
            )

        return report
