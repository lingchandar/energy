"""
QuantAlpha AI — Model Evaluation Metrics
==========================================
Production evaluation metrics for real-money model comparison.

NOT the usual sklearn accuracy/F1 — these are investment-outcome
metrics that tell you whether a model is safe to trade with.

Four metric families:
1. Directional accuracy — did the model call up/down correctly?
2. Calibration — when it says 80% confidence, does it win ~80%?
3. Volatility-day performance — does it survive regime shifts?
4. Historical decision validation — how did past live calls perform?
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


@dataclass
class MetricResult:
    """Single metric value with context."""
    name: str
    value: float
    # Higher is better for all metrics (risk-adjusted)
    higher_is_better: bool = True
    # Is this metric critical for promotion decisions?
    is_promotion_gate: bool = False
    details: dict = field(default_factory=dict)


@dataclass
class ModelMetrics:
    """
    Complete evaluation report for a single model on a validation window.

    Used to compare Champion vs Challenger.  Every metric is designed
    to answer: "Is this model safe to deploy with real capital?"
    """

    model_id: str
    model_version: str
    evaluation_window_start: str
    evaluation_window_end: str
    n_predictions: int

    # Core metrics
    directional_accuracy: float = 0.0          # % of correct up/down calls
    directional_accuracy_by_bucket: dict = field(default_factory=dict)

    # Calibration
    calibration_error: float = 1.0             # ECE — lower is better
    calibration_curve: dict = field(default_factory=dict)

    # Volatility-day performance
    vol_day_accuracy: float = 0.0              # Accuracy on high-vol days
    vol_day_avg_score_delta: float = 0.0       # Avg score change in vol days
    vol_day_count: int = 0

    # Decision quality
    strong_buy_hit_rate: float = 0.0           # % of STRONG_BUY that were profitable
    strong_sell_hit_rate: float = 0.0          # % of STRONG_SELL that avoided loss
    false_strong_buy_rate: float = 0.0         # % of STRONG_BUY that lost money

    # P&L proxy
    avg_return_top_decile: float = 0.0         # Avg return of top-10% scored stocks
    avg_return_bottom_decile: float = 0.0      # Avg return of bottom-10%
    long_short_spread: float = 0.0             # Top decile return − bottom decile

    # Rank correlation
    rank_ic: float = 0.0                       # Spearman rank IC (score vs forward return)
    rank_ic_ir: float = 0.0                    # IC Information Ratio (mean IC / std IC)

    # All individual metric results for extensibility
    all_metrics: list[MetricResult] = field(default_factory=list)

    def to_dict(self) -> dict:
        """Serialize for MLflow logging."""
        return {
            "directional_accuracy": self.directional_accuracy,
            "calibration_error": self.calibration_error,
            "vol_day_accuracy": self.vol_day_accuracy,
            "strong_buy_hit_rate": self.strong_buy_hit_rate,
            "false_strong_buy_rate": self.false_strong_buy_rate,
            "long_short_spread": self.long_short_spread,
            "rank_ic": self.rank_ic,
            "rank_ic_ir": self.rank_ic_ir,
            "n_predictions": self.n_predictions,
        }


def compute_directional_accuracy(
    predicted_scores: pd.Series,
    actual_returns: pd.Series,
    neutral_band: float = 5.0,
) -> tuple[float, dict]:
    """
    Directional accuracy: did the model correctly call up vs down?

    Parameters
    ----------
    predicted_scores : pd.Series
        Model scores in [0, 100].  >50 = bullish, <50 = bearish.
    actual_returns : pd.Series
        Realised forward returns (%).
    neutral_band : float
        Width of the neutral zone around 50 (predictions within
        50 ± neutral_band are excluded — we only judge clear calls).

    Returns
    -------
    (overall_accuracy, by_bucket_dict)
    """
    if len(predicted_scores) == 0:
        return 0.0, {}

    df = pd.DataFrame({
        "score": predicted_scores,
        "actual": actual_returns,
    }).dropna()

    # Exclude neutral predictions (model wasn't confident enough)
    df_clear = df[
        (df["score"] > 50 + neutral_band) |
        (df["score"] < 50 - neutral_band)
    ]

    if len(df_clear) == 0:
        return 0.0, {"all_neutral": True}

    predicted_up = df_clear["score"] > 50
    actual_up = df_clear["actual"] > 0
    correct = (predicted_up == actual_up)
    overall = float(correct.mean())

    # Accuracy by confidence bucket
    by_bucket: dict[str, float] = {}
    buckets = [
        ("strong_bearish", 0, 20),
        ("bearish", 20, 45),
        ("bullish", 55, 80),
        ("strong_bullish", 80, 100),
    ]
    for name, low, high in buckets:
        mask = (df["score"] >= low) & (df["score"] < high)
        subset = df[mask]
        if len(subset) > 5:
            if low < 50:
                by_bucket[name] = float((subset["actual"] < 0).mean())
            else:
                by_bucket[name] = float((subset["actual"] > 0).mean())

    return overall, by_bucket


def compute_calibration_error(
    predicted_confidences: pd.Series,
    actual_hit: pd.Series,
    n_bins: int = 10,
) -> tuple[float, dict]:
    """
    Expected Calibration Error (ECE).

    When the model says 80% confidence, we should see ~80% wins.

    Parameters
    ----------
    predicted_confidences : pd.Series
        Model confidence in [0, 1].
    actual_hit : pd.Series
        Binary: 1 if the prediction was correct, 0 if wrong.
    n_bins : int
        Number of calibration bins.

    Returns
    -------
    (ece, calibration_curve_dict)
        ECE is in [0, 1].  Lower is better.  0.0 = perfectly calibrated.
    """
    if len(predicted_confidences) == 0:
        return 1.0, {}

    df = pd.DataFrame({
        "conf": predicted_confidences,
        "hit": actual_hit,
    }).dropna()

    bins = np.linspace(0, 1, n_bins + 1)
    curve: dict[str, dict[str, float]] = {}
    ece = 0.0

    for i in range(n_bins):
        mask = (df["conf"] >= bins[i]) & (df["conf"] < bins[i + 1])
        subset = df[mask]
        bin_name = f"{bins[i]:.1f}-{bins[i+1]:.1f}"

        if len(subset) == 0:
            curve[bin_name] = {
                "avg_confidence": (bins[i] + bins[i + 1]) / 2,
                "actual_accuracy": 0.0,
                "count": 0,
            }
            continue

        avg_conf = float(subset["conf"].mean())
        actual_acc = float(subset["hit"].mean())
        count = len(subset)

        curve[bin_name] = {
            "avg_confidence": round(avg_conf, 4),
            "actual_accuracy": round(actual_acc, 4),
            "count": count,
        }

        # Weighted contribution to ECE
        ece += (count / len(df)) * abs(avg_conf - actual_acc)

    return round(float(ece), 4), curve


def compute_volatility_day_metrics(
    predicted_scores: pd.Series,
    actual_returns: pd.Series,
    daily_volatility: pd.Series,
    vol_threshold_percentile: float = 80.0,
) -> dict:
    """
    Evaluate model performance specifically on high-volatility days.

    A model that's accurate in calm markets but blind during vol spikes
    is dangerous for real money.

    Parameters
    ----------
    predicted_scores : pd.Series
        Model scores in [0, 100].
    actual_returns : pd.Series
        Realised forward returns.
    daily_volatility : pd.Series
        Realised volatility (e.g., |daily return| or VIX level).
    vol_threshold_percentile : float
        Top X percentile of volatility days to evaluate.
    """
    df = pd.DataFrame({
        "score": predicted_scores,
        "actual": actual_returns,
        "vol": daily_volatility,
    }).dropna()

    if len(df) == 0:
        return {"vol_day_accuracy": 0.0, "vol_day_count": 0}

    vol_threshold = df["vol"].quantile(vol_threshold_percentile / 100)
    vol_days = df[df["vol"] >= vol_threshold]
    calm_days = df[df["vol"] < vol_threshold]

    results: dict = {"vol_day_count": len(vol_days)}

    if len(vol_days) > 3:
        predicted_up = vol_days["score"] > 50
        actual_up = vol_days["actual"] > 0
        results["vol_day_accuracy"] = float((predicted_up == actual_up).mean())
        results["vol_day_avg_return_when_bullish"] = float(
            vol_days[vol_days["score"] > 60]["actual"].mean()
        ) if len(vol_days[vol_days["score"] > 60]) > 0 else 0.0
    else:
        results["vol_day_accuracy"] = 0.0

    if len(calm_days) > 3:
        predicted_up = calm_days["score"] > 50
        actual_up = calm_days["actual"] > 0
        results["calm_day_accuracy"] = float((predicted_up == actual_up).mean())
    else:
        results["calm_day_accuracy"] = 0.0

    # Accuracy gap: if this is large, the model is brittle
    results["vol_calm_accuracy_gap"] = abs(
        results.get("calm_day_accuracy", 0) - results.get("vol_day_accuracy", 0)
    )

    return results


def compute_decision_quality(
    predicted_scores: pd.Series,
    actual_returns: pd.Series,
) -> dict:
    """
    Evaluate the quality of extreme decisions (STRONG_BUY, STRONG_SELL).

    These are the calls that move real capital.  A model with 60%
    overall accuracy but 40% STRONG_BUY hit rate is worse than useless.
    """
    df = pd.DataFrame({
        "score": predicted_scores,
        "actual": actual_returns,
    }).dropna()

    results: dict = {}

    # STRONG_BUY (score ≥ 80): should be profitable
    strong_buy = df[df["score"] >= 80]
    if len(strong_buy) > 3:
        results["strong_buy_hit_rate"] = float((strong_buy["actual"] > 0).mean())
        results["strong_buy_avg_return"] = float(strong_buy["actual"].mean())
        results["strong_buy_count"] = len(strong_buy)
        # False strong buy: model was very confident but lost money
        results["false_strong_buy_rate"] = float((strong_buy["actual"] < -5).mean())
    else:
        results["strong_buy_hit_rate"] = 0.0
        results["strong_buy_count"] = 0

    # STRONG_SELL (score ≤ 20): should underperform
    strong_sell = df[df["score"] <= 20]
    if len(strong_sell) > 3:
        results["strong_sell_hit_rate"] = float((strong_sell["actual"] < 0).mean())
        results["strong_sell_avg_return"] = float(strong_sell["actual"].mean())
        results["strong_sell_count"] = len(strong_sell)
    else:
        results["strong_sell_hit_rate"] = 0.0
        results["strong_sell_count"] = 0

    return results


def compute_rank_metrics(
    predicted_scores: pd.Series,
    actual_returns: pd.Series,
) -> dict:
    """
    Rank-based metrics: the gold standard for stock-scoring models.

    Rank IC (Information Coefficient) = Spearman correlation between
    predicted scores and actual returns.  A good quant model has
    IC > 0.05, excellent > 0.10.

    IC IR (Information Ratio) = mean(IC) / std(IC) across time periods.
    Higher = more consistent.
    """
    from scipy.stats import spearmanr

    df = pd.DataFrame({
        "score": predicted_scores,
        "actual": actual_returns,
    }).dropna()

    if len(df) < 10:
        return {"rank_ic": 0.0, "rank_ic_ir": 0.0}

    # Overall Spearman IC
    ic, _ = spearmanr(df["score"], df["actual"])

    # Long-short spread: top 10% vs bottom 10%
    n_decile = max(1, len(df) // 10)
    sorted_df = df.sort_values("score", ascending=False)
    top_decile_return = float(sorted_df.head(n_decile)["actual"].mean())
    bottom_decile_return = float(sorted_df.tail(n_decile)["actual"].mean())

    return {
        "rank_ic": round(float(ic), 4),
        "long_short_spread": round(top_decile_return - bottom_decile_return, 4),
        "avg_return_top_decile": round(top_decile_return, 4),
        "avg_return_bottom_decile": round(bottom_decile_return, 4),
    }


def compute_historical_decision_validation(
    past_predictions: pd.DataFrame,
) -> dict:
    """
    Evaluate against the Historical Decision Validation log — realized
    outcomes of PAST LIVE predictions, not backtest numbers.

    Parameters
    ----------
    past_predictions : pd.DataFrame
        Must have columns:
        - predicted_score: float (0-100)
        - predicted_confidence: float (0-1)
        - actual_return_pct: float
        - recommendation: str (STRONG_BUY/BUY/HOLD/SELL/STRONG_SELL)
        - regime_at_prediction: str (BULL/BEAR/CRASH/etc.)
        - was_profitable: bool
    """
    if past_predictions.empty:
        return {"has_live_history": False}

    results: dict = {"has_live_history": True}
    df = past_predictions.copy()

    # Overall live hit rate
    results["live_hit_rate"] = float(df["was_profitable"].mean())
    results["live_prediction_count"] = len(df)

    # Hit rate by recommendation type
    for rec in ["STRONG_BUY", "BUY", "HOLD", "SELL", "STRONG_SELL"]:
        subset = df[df["recommendation"] == rec]
        if len(subset) > 0:
            results[f"live_{rec.lower()}_hit_rate"] = float(subset["was_profitable"].mean())
            results[f"live_{rec.lower()}_count"] = len(subset)
            results[f"live_{rec.lower()}_avg_return"] = float(subset["actual_return_pct"].mean())

    # Hit rate by regime
    for regime in df["regime_at_prediction"].unique():
        subset = df[df["regime_at_prediction"] == regime]
        if len(subset) > 5:
            results[f"live_regime_{regime.lower()}_hit_rate"] = float(
                subset["was_profitable"].mean()
            )

    # Avg return of bullish calls
    bullish = df[df["predicted_score"] > 60]
    if len(bullish) > 0:
        results["live_bullish_avg_return"] = float(bullish["actual_return_pct"].mean())

    return results
