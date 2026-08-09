"""
QuantAlpha AI — Model Promotion Rules
========================================
Decides whether the Challenger model replaces the Champion.

Core principle: **ties go to the Champion**.  Don't replace a working
model for a marginal, possibly noisy, improvement.

Promotion gates (ALL must pass):
1. Challenger beats Champion on the PRIMARY metric (rank IC)
2. Challenger does NOT regress on vol-day accuracy beyond tolerance
3. STRONG_BUY false positive rate does not increase
4. Calibration error does not worsen significantly

Only if all gates pass → promote.  Otherwise → keep Champion.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from typing import Optional

from app.ml.retraining.evaluation.metrics import ModelMetrics

logger = logging.getLogger(__name__)


class PromotionDecision(str, Enum):
    PROMOTE = "PROMOTE"        # Challenger replaces Champion
    RETAIN = "RETAIN"          # Champion stays (Challenger not good enough)
    BLOCK = "BLOCK"            # Challenger is dangerous (regression on safety)
    NO_CHAMPION = "NO_CHAMPION"  # No existing Champion — auto-promote


@dataclass
class PromotionGateResult:
    """Result of a single promotion gate check."""
    gate_name: str
    passed: bool
    champion_value: float
    challenger_value: float
    threshold: float
    reason: str


@dataclass
class PromotionReport:
    """
    Complete report of the promotion decision.

    This report is persisted to the audit log so you can reconstruct
    exactly WHY a model was or wasn't promoted.
    """
    decision: PromotionDecision
    champion_id: str
    challenger_id: str
    gates: list[PromotionGateResult]
    primary_metric_improvement: float
    timestamp: datetime = field(default_factory=datetime.utcnow)
    reason_summary: str = ""

    def to_dict(self) -> dict:
        """Serialize for logging/persistence."""
        return {
            "decision": self.decision.value,
            "champion_id": self.champion_id,
            "challenger_id": self.challenger_id,
            "primary_metric_improvement": round(self.primary_metric_improvement, 6),
            "reason_summary": self.reason_summary,
            "timestamp": self.timestamp.isoformat(),
            "gates": [
                {
                    "gate": g.gate_name,
                    "passed": g.passed,
                    "champion": round(g.champion_value, 4),
                    "challenger": round(g.challenger_value, 4),
                    "threshold": round(g.threshold, 4),
                    "reason": g.reason,
                }
                for g in self.gates
            ],
        }


@dataclass
class PromotionConfig:
    """Tunable thresholds for the promotion decision."""

    # Primary metric: rank IC.  Challenger must BEAT champion by this margin.
    # Setting this > 0 prevents promoting on noise.
    primary_metric_min_improvement: float = 0.005  # +0.5pp rank IC

    # Vol-day accuracy: challenger must not regress more than this.
    vol_day_max_regression: float = 0.05  # 5pp tolerance

    # False STRONG_BUY rate: challenger must not be worse by more than this.
    false_strong_buy_max_increase: float = 0.03  # 3pp tolerance

    # Calibration: challenger ECE must not be worse by more than this.
    calibration_max_regression: float = 0.02  # 2pp tolerance

    # STRONG_BUY hit rate: challenger must not drop more than this.
    strong_buy_hit_min_threshold: float = 0.55  # At least 55% hit rate

    # Long-short spread: must stay positive (model ranks stocks correctly).
    min_long_short_spread: float = 0.0


class PromotionDecider:
    """
    Compares Champion and Challenger metrics to decide promotion.

    Gate logic:

        PROMOTE if ALL gates pass:
            1. rank_IC(challenger) > rank_IC(champion) + min_improvement
            2. vol_accuracy(challenger) >= vol_accuracy(champion) - tolerance
            3. false_SB_rate(challenger) <= false_SB_rate(champion) + tolerance
            4. ECE(challenger) <= ECE(champion) + tolerance
            5. strong_buy_hit(challenger) >= absolute_minimum
            6. long_short_spread(challenger) > 0

        BLOCK if ANY critical regression:
            - vol_day_accuracy drops > 15pp
            - false_strong_buy_rate increases > 10pp
            - long_short_spread goes negative

        RETAIN otherwise.

    Usage::

        decider = PromotionDecider()
        report = decider.decide(champion_metrics, challenger_metrics)
        if report.decision == PromotionDecision.PROMOTE:
            registry.promote(challenger_id)
    """

    def __init__(self, config: Optional[PromotionConfig] = None):
        self.config = config or PromotionConfig()

    def decide(
        self,
        champion: Optional[ModelMetrics],
        challenger: ModelMetrics,
    ) -> PromotionReport:
        """
        Compare Champion vs Challenger and decide.

        Parameters
        ----------
        champion : ModelMetrics or None
            Current production model metrics.  None if no Champion exists.
        challenger : ModelMetrics
            Newly trained model metrics.

        Returns
        -------
        PromotionReport
        """
        # Auto-promote if no champion exists
        if champion is None:
            logger.info("No Champion exists — auto-promoting Challenger %s", challenger.model_id)
            return PromotionReport(
                decision=PromotionDecision.NO_CHAMPION,
                champion_id="none",
                challenger_id=challenger.model_id,
                gates=[],
                primary_metric_improvement=challenger.rank_ic,
                reason_summary="No existing Champion model. Challenger auto-promoted.",
            )

        gates: list[PromotionGateResult] = []
        cfg = self.config

        # ── Gate 1: Primary metric (Rank IC) ──────────────────────────
        ic_improvement = challenger.rank_ic - champion.rank_ic
        gate1 = PromotionGateResult(
            gate_name="primary_metric_rank_ic",
            passed=ic_improvement >= cfg.primary_metric_min_improvement,
            champion_value=champion.rank_ic,
            challenger_value=challenger.rank_ic,
            threshold=cfg.primary_metric_min_improvement,
            reason=(
                f"Challenger IC={challenger.rank_ic:.4f} vs Champion IC={champion.rank_ic:.4f}, "
                f"improvement={ic_improvement:+.4f} (need ≥{cfg.primary_metric_min_improvement:+.4f})"
            ),
        )
        gates.append(gate1)

        # ── Gate 2: Volatility-day performance ────────────────────────
        vol_regression = champion.vol_day_accuracy - challenger.vol_day_accuracy
        gate2 = PromotionGateResult(
            gate_name="vol_day_no_regression",
            passed=vol_regression <= cfg.vol_day_max_regression,
            champion_value=champion.vol_day_accuracy,
            challenger_value=challenger.vol_day_accuracy,
            threshold=cfg.vol_day_max_regression,
            reason=(
                f"Vol-day accuracy: Champion={champion.vol_day_accuracy:.4f}, "
                f"Challenger={challenger.vol_day_accuracy:.4f}, "
                f"regression={vol_regression:+.4f} (max allowed={cfg.vol_day_max_regression:.4f})"
            ),
        )
        gates.append(gate2)

        # ── Gate 3: False STRONG_BUY rate ─────────────────────────────
        fsb_increase = challenger.false_strong_buy_rate - champion.false_strong_buy_rate
        gate3 = PromotionGateResult(
            gate_name="false_strong_buy_no_increase",
            passed=fsb_increase <= cfg.false_strong_buy_max_increase,
            champion_value=champion.false_strong_buy_rate,
            challenger_value=challenger.false_strong_buy_rate,
            threshold=cfg.false_strong_buy_max_increase,
            reason=(
                f"False SB rate: Champion={champion.false_strong_buy_rate:.4f}, "
                f"Challenger={challenger.false_strong_buy_rate:.4f}, "
                f"increase={fsb_increase:+.4f}"
            ),
        )
        gates.append(gate3)

        # ── Gate 4: Calibration ───────────────────────────────────────
        cal_regression = challenger.calibration_error - champion.calibration_error
        gate4 = PromotionGateResult(
            gate_name="calibration_no_regression",
            passed=cal_regression <= cfg.calibration_max_regression,
            champion_value=champion.calibration_error,
            challenger_value=challenger.calibration_error,
            threshold=cfg.calibration_max_regression,
            reason=(
                f"ECE: Champion={champion.calibration_error:.4f}, "
                f"Challenger={challenger.calibration_error:.4f}"
            ),
        )
        gates.append(gate4)

        # ── Gate 5: STRONG_BUY absolute minimum ──────────────────────
        gate5 = PromotionGateResult(
            gate_name="strong_buy_hit_minimum",
            passed=challenger.strong_buy_hit_rate >= cfg.strong_buy_hit_min_threshold,
            champion_value=champion.strong_buy_hit_rate,
            challenger_value=challenger.strong_buy_hit_rate,
            threshold=cfg.strong_buy_hit_min_threshold,
            reason=(
                f"SB hit rate: Challenger={challenger.strong_buy_hit_rate:.4f} "
                f"(minimum={cfg.strong_buy_hit_min_threshold:.4f})"
            ),
        )
        gates.append(gate5)

        # ── Gate 6: Long-short spread positive ────────────────────────
        gate6 = PromotionGateResult(
            gate_name="long_short_spread_positive",
            passed=challenger.long_short_spread > cfg.min_long_short_spread,
            champion_value=champion.long_short_spread,
            challenger_value=challenger.long_short_spread,
            threshold=cfg.min_long_short_spread,
            reason=(
                f"L/S spread: Challenger={challenger.long_short_spread:.4f} "
                f"(must be >{cfg.min_long_short_spread:.4f})"
            ),
        )
        gates.append(gate6)

        # ── Decision ──────────────────────────────────────────────────
        all_passed = all(g.passed for g in gates)

        # Check for BLOCK-level regressions (dangerous)
        is_blocked = (
            vol_regression > 0.15  # 15pp vol-day regression
            or fsb_increase > 0.10  # 10pp false SB increase
            or challenger.long_short_spread < -0.01  # Negative L/S = inverted
        )

        if is_blocked:
            decision = PromotionDecision.BLOCK
            summary = self._build_block_reason(vol_regression, fsb_increase, challenger)
        elif all_passed:
            decision = PromotionDecision.PROMOTE
            summary = (
                f"Challenger {challenger.model_id} PROMOTED. "
                f"Rank IC improved by {ic_improvement:+.4f}. "
                f"All {len(gates)} safety gates passed."
            )
        else:
            decision = PromotionDecision.RETAIN
            failed_gates = [g.gate_name for g in gates if not g.passed]
            summary = (
                f"Champion RETAINED. Challenger failed {len(failed_gates)} gate(s): "
                f"{', '.join(failed_gates)}. Ties go to the Champion."
            )

        report = PromotionReport(
            decision=decision,
            champion_id=champion.model_id,
            challenger_id=challenger.model_id,
            gates=gates,
            primary_metric_improvement=ic_improvement,
            reason_summary=summary,
        )

        log_fn = logger.info if decision == PromotionDecision.PROMOTE else logger.warning
        log_fn("Promotion decision: %s — %s", decision.value, summary)

        return report

    @staticmethod
    def _build_block_reason(
        vol_regression: float,
        fsb_increase: float,
        challenger: ModelMetrics,
    ) -> str:
        reasons: list[str] = []
        if vol_regression > 0.15:
            reasons.append(f"vol-day accuracy regressed by {vol_regression:.0%}")
        if fsb_increase > 0.10:
            reasons.append(f"false STRONG_BUY rate increased by {fsb_increase:.0%}")
        if challenger.long_short_spread < -0.01:
            reasons.append(
                f"long/short spread is NEGATIVE ({challenger.long_short_spread:.4f}) — "
                "model ranking is inverted"
            )
        return (
            f"Challenger BLOCKED — dangerous regression detected: "
            f"{'; '.join(reasons)}. Model is unsafe for deployment."
        )
