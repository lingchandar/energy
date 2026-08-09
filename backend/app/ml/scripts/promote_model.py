"""
QuantAlpha AI — MLflow Model Promotion/Rollback Script
========================================================
CLI tool invoked by GitHub Actions to promote or rollback models
in the MLflow registry.

Usage:
    python -m app.ml.scripts.promote_model --version v20260710.1630 --action promote
    python -m app.ml.scripts.promote_model --engine FUNDAMENTAL --version v20260703.1100 --action rollback --reason "Vol-day regression"
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime

from app.ml.core.model_registry import ModelRegistry
from app.ml.core.types import EngineType

logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
logger = logging.getLogger(__name__)


def main() -> None:
    parser = argparse.ArgumentParser(description="Promote or rollback MLflow model")
    parser.add_argument("--engine", type=str, default="all", help="Engine type or 'all'")
    parser.add_argument("--version", type=str, required=True, help="Model version to promote/restore")
    parser.add_argument("--action", type=str, required=True, choices=["promote", "rollback"])
    parser.add_argument("--reason", type=str, default="", help="Reason for rollback")
    args = parser.parse_args()

    registry = ModelRegistry()

    engines = (
        [EngineType(args.engine)]
        if args.engine != "all"
        else [et for et in EngineType if et != EngineType.EXPLAINABLE_AI]
    )

    for engine_type in engines:
        try:
            if args.action == "promote":
                _promote(registry, engine_type, args.version)
            else:
                _rollback(registry, engine_type, args.version, args.reason)
        except Exception:
            logger.exception("Failed to %s %s", args.action, engine_type.value)
            sys.exit(1)


def _promote(registry: ModelRegistry, engine_type: EngineType, version: str) -> None:
    """Promote challenger to Production, archive old champion."""
    # Find current production model
    old_champion = registry.get_production_version(engine_type)
    old_version = old_champion if old_champion else "none"

    if old_champion:
        logger.info("Archiving old Champion: %s/%s", engine_type.value, old_champion)
        registry.transition_model_stage(engine_type, old_champion, "Archived")

    logger.info("Promoting to Production: %s/%s", engine_type.value, version)
    registry.transition_model_stage(engine_type, version, "Production")

    # Output for GitHub Actions
    print(f"OLD_CHAMPION={old_version}")
    print(f"NEW_CHAMPION={version}")
    logger.info("✅ Promotion complete: %s → %s", old_version, version)


def _rollback(
    registry: ModelRegistry,
    engine_type: EngineType,
    target_version: str,
    reason: str,
) -> None:
    """Rollback: archive current production, restore target version."""
    current = registry.get_production_version(engine_type)

    if current:
        logger.info("Demoting current model: %s/%s", engine_type.value, current)
        registry.transition_model_stage(engine_type, current, "Archived")
        print(f"DEMOTED_VERSION={current}")

    logger.info(
        "Restoring model: %s/%s (reason: %s)",
        engine_type.value, target_version, reason,
    )
    registry.transition_model_stage(engine_type, target_version, "Production")

    print(f"RESTORED_VERSION={target_version}")
    logger.info("✅ Rollback complete")


if __name__ == "__main__":
    main()
