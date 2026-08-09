"""
QuantAlpha AI — Retraining Audit Log
======================================
Every retraining cycle is logged with full details:
- Both models' metrics
- The promotion decision and why
- Configuration used
- Data window information

This log itself feeds the platform's Historical Decision Validation
feature — you can look back and see whether promotion decisions
were correct.
"""

from __future__ import annotations

import json
import logging
import os
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

from app.ml.retraining.evaluation.metrics import ModelMetrics
from app.ml.retraining.promotion import PromotionReport

logger = logging.getLogger(__name__)


@dataclass
class RetrainingCycleRecord:
    """One complete retraining cycle record."""

    cycle_id: str
    timestamp: datetime
    engine_type: str
    trading_mode: str

    # Data window
    training_data_start: str
    training_data_end: str
    validation_window_start: str
    validation_window_end: str
    new_data_rows_appended: int

    # Models
    champion_id: str
    champion_version: str
    challenger_id: str
    challenger_version: str

    # Metrics
    champion_metrics: dict
    challenger_metrics: dict

    # Decision
    promotion_report: dict
    decision: str  # PROMOTE / RETAIN / BLOCK / NO_CHAMPION

    # Status
    status: str = "COMPLETED"  # COMPLETED / FAILED / ROLLED_BACK
    error_message: Optional[str] = None
    duration_seconds: float = 0.0

    def to_json(self) -> str:
        """Serialize to JSON string."""
        return json.dumps(self.__dict__, default=str, indent=2)


class AuditLog:
    """
    Append-only audit log for retraining cycles.

    Stores records as JSONL (one JSON object per line) for easy
    querying with standard tools (grep, jq, pandas).

    Log location: ``{audit_dir}/retraining_audit.jsonl``
    """

    def __init__(self, audit_dir: str = "audit"):
        self.audit_dir = Path(audit_dir)
        self.audit_dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.audit_dir / "retraining_audit.jsonl"

    def record_cycle(self, record: RetrainingCycleRecord) -> None:
        """Append a retraining cycle record to the audit log."""
        with open(self.log_path, "a", encoding="utf-8") as f:
            f.write(record.to_json().replace("\n", " ") + "\n")

        logger.info(
            "Audit: cycle=%s engine=%s decision=%s champion=%s challenger=%s",
            record.cycle_id,
            record.engine_type,
            record.decision,
            record.champion_id,
            record.challenger_id,
        )

    def get_history(
        self,
        engine_type: Optional[str] = None,
        last_n: int = 50,
    ) -> list[dict]:
        """
        Read recent audit records.

        Parameters
        ----------
        engine_type : str, optional
            Filter by engine type.
        last_n : int
            Number of most recent records to return.
        """
        if not self.log_path.exists():
            return []

        records: list[dict] = []
        with open(self.log_path, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if not line:
                    continue
                try:
                    record = json.loads(line)
                    if engine_type is None or record.get("engine_type") == engine_type:
                        records.append(record)
                except json.JSONDecodeError:
                    continue

        return records[-last_n:]

    def get_promotion_rate(self, engine_type: Optional[str] = None) -> dict:
        """
        Compute promotion statistics over the audit history.

        Returns
        -------
        dict with keys: total_cycles, promotions, retentions, blocks,
            promotion_rate, avg_ic_improvement_on_promote.
        """
        history = self.get_history(engine_type=engine_type, last_n=1000)
        if not history:
            return {"total_cycles": 0}

        decisions = [r.get("decision", "UNKNOWN") for r in history]
        promotions = sum(1 for d in decisions if d in ("PROMOTE", "NO_CHAMPION"))
        retentions = sum(1 for d in decisions if d == "RETAIN")
        blocks = sum(1 for d in decisions if d == "BLOCK")

        ic_improvements = [
            r.get("promotion_report", {}).get("primary_metric_improvement", 0)
            for r in history
            if r.get("decision") == "PROMOTE"
        ]

        return {
            "total_cycles": len(history),
            "promotions": promotions,
            "retentions": retentions,
            "blocks": blocks,
            "promotion_rate": round(promotions / len(history), 4),
            "avg_ic_improvement_on_promote": round(
                sum(ic_improvements) / max(len(ic_improvements), 1), 6
            ),
        }
