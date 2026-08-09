"""
QuantAlpha AI — Evaluate Champion vs Challenger
==================================================
CLI tool invoked by GitHub Actions to run the evaluation harness
and generate the comparison report.

Outputs:
  - PROMOTION_DECISION=PROMOTE|RETAIN|BLOCK (parsed by workflow)
  - comparison.md (human-readable report attached to PR)
  - metrics.json (machine-readable metrics for both models)
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from datetime import datetime
from pathlib import Path

import pandas as pd

from app.ml.core.types import EngineType, TradingMode
from app.ml.retraining.evaluation.harness import EvaluationHarness
from app.ml.retraining.promotion import PromotionDecider, PromotionConfig

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate Champion vs Challenger")
    parser.add_argument("--challenger-dir", type=str, required=True)
    parser.add_argument("--challenger-version", type=str, required=True)
    parser.add_argument("--engine", type=str, default="all")
    parser.add_argument("--trading-mode", type=str, default="POSITION")
    parser.add_argument("--report-dir", type=str, required=True)
    args = parser.parse_args()

    report_dir = Path(args.report_dir)
    report_dir.mkdir(parents=True, exist_ok=True)

    harness = EvaluationHarness()
    decider = PromotionDecider()

    # Load validation predictions and actuals
    # (In production, these come from the DB or the challenger-dir artifact)
    challenger_preds = pd.read_parquet(
        os.path.join(args.challenger_dir, "challenger_predictions.parquet")
    )
    champion_preds_path = os.path.join(args.challenger_dir, "champion_predictions.parquet")
    champion_preds = (
        pd.read_parquet(champion_preds_path)
        if os.path.exists(champion_preds_path)
        else None
    )
    actuals = pd.read_parquet(
        os.path.join(args.challenger_dir, "validation_actuals.parquet")
    )

    # Live decision history (optional)
    live_path = os.path.join(args.challenger_dir, "live_decisions.parquet")
    live_decisions = pd.read_parquet(live_path) if os.path.exists(live_path) else None

    # Evaluate Challenger
    challenger_metrics = harness.evaluate(
        model_id=f"challenger_{args.challenger_version}",
        model_version=args.challenger_version,
        predictions=challenger_preds,
        actuals=actuals,
        past_live_decisions=live_decisions,
    )

    # Evaluate Champion (if exists)
    champion_metrics = None
    if champion_preds is not None:
        champion_metrics = harness.evaluate(
            model_id="champion_current",
            model_version="current",
            predictions=champion_preds,
            actuals=actuals,
            past_live_decisions=live_decisions,
        )

    # Decide
    report = decider.decide(champion_metrics, challenger_metrics)

    # Output the decision for GitHub Actions
    print(f"PROMOTION_DECISION={report.decision.value}")

    # Write machine-readable report
    metrics_output = {
        "timestamp": datetime.utcnow().isoformat(),
        "challenger_version": args.challenger_version,
        "decision": report.decision.value,
        "champion_metrics": champion_metrics.to_dict() if champion_metrics else {},
        "challenger_metrics": challenger_metrics.to_dict(),
        "promotion_report": report.to_dict(),
    }
    with open(report_dir / "metrics.json", "w") as f:
        json.dump(metrics_output, f, indent=2, default=str)

    # Write human-readable report (for PR body)
    md_report = _generate_markdown_report(
        champion_metrics, challenger_metrics, report, args.challenger_version,
    )
    with open(report_dir / "comparison.md", "w") as f:
        f.write(md_report)

    logger.info("Reports written to %s", report_dir)


def _generate_markdown_report(champion, challenger, report, version: str) -> str:
    """Generate a human-readable comparison report."""
    lines = [
        f"### Challenger: `{version}`",
        f"**Decision: {report.decision.value}**",
        "",
        "| Metric | Champion | Challenger | Δ | Gate |",
        "|--------|----------|------------|---|------|",
    ]

    if champion:
        rows = [
            ("Directional Accuracy", champion.directional_accuracy, challenger.directional_accuracy),
            ("Rank IC", champion.rank_ic, challenger.rank_ic),
            ("L/S Spread", champion.long_short_spread, challenger.long_short_spread),
            ("Calibration Error (ECE)", champion.calibration_error, challenger.calibration_error),
            ("Vol-Day Accuracy", champion.vol_day_accuracy, challenger.vol_day_accuracy),
            ("STRONG_BUY Hit Rate", champion.strong_buy_hit_rate, challenger.strong_buy_hit_rate),
            ("False STRONG_BUY Rate", champion.false_strong_buy_rate, challenger.false_strong_buy_rate),
        ]

        gate_lookup = {g.gate_name: g for g in report.gates}

        for name, champ_val, chal_val in rows:
            delta = chal_val - champ_val
            delta_str = f"{delta:+.4f}"

            # Find matching gate
            gate_name_map = {
                "Directional Accuracy": "primary_metric_rank_ic",
                "Rank IC": "primary_metric_rank_ic",
                "Vol-Day Accuracy": "vol_day_no_regression",
                "False STRONG_BUY Rate": "false_strong_buy_no_increase",
                "Calibration Error (ECE)": "calibration_no_regression",
                "STRONG_BUY Hit Rate": "strong_buy_hit_minimum",
                "L/S Spread": "long_short_spread_positive",
            }
            gate_key = gate_name_map.get(name, "")
            gate = gate_lookup.get(gate_key)
            gate_str = "✅" if (gate and gate.passed) else ("❌" if gate else "—")

            lines.append(f"| {name} | {champ_val:.4f} | {chal_val:.4f} | {delta_str} | {gate_str} |")
    else:
        lines.append("| | — | | | |")
        lines.append(f"| Directional Accuracy | N/A | {challenger.directional_accuracy:.4f} | — | ✅ |")
        lines.append(f"| Rank IC | N/A | {challenger.rank_ic:.4f} | — | ✅ |")

    lines.extend([
        "",
        "#### Gate Results",
        "",
    ])

    for gate in report.gates:
        icon = "✅" if gate.passed else "❌"
        lines.append(f"- {icon} **{gate.gate_name}**: {gate.reason}")

    lines.extend([
        "",
        f"> {report.reason_summary}",
    ])

    return "\n".join(lines)


if __name__ == "__main__":
    main()
