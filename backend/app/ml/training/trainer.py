"""
QuantAlpha AI — Training Orchestrator
=======================================
Coordinates model training with walk-forward validation,
MLflow logging, and batch training across all engines.
"""

from __future__ import annotations

import logging
import time
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.config import TrainingConfig
from app.ml.core.model_registry import ModelRegistry
from app.ml.core.types import EngineType, TradingMode, TrainingResult

logger = logging.getLogger(__name__)


class EngineTrainer:
    """
    Orchestrates training for any specialist engine.

    Features
    --------
    * Walk-forward validation (time-respecting splits).
    * MLflow experiment tracking.
    * Batch training across all engines.

    Usage::

        trainer = EngineTrainer(registry=ModelRegistry())
        result = await trainer.train_engine(
            engine=FundamentalEngine(),
            data_loader=my_data_loader,
            trading_mode=TradingMode.POSITION,
        )
    """

    def __init__(
        self,
        registry: Optional[ModelRegistry] = None,
        config: Optional[TrainingConfig] = None,
    ):
        self.registry = registry or ModelRegistry()
        self.config = config or TrainingConfig()

    async def train_engine(
        self,
        engine: BaseEngine,
        data_loader: Callable[..., pd.DataFrame],
        trading_mode: TradingMode,
    ) -> TrainingResult:
        """
        Train a single engine using walk-forward validation.

        Parameters
        ----------
        engine : BaseEngine
            The engine to train.
        data_loader : Callable
            Function that returns a DataFrame of features + targets.
        trading_mode : TradingMode
            Determines target horizon and feature selection.

        Returns
        -------
        TrainingResult
        """
        logger.info(
            "Training %s for %s mode...",
            engine.engine_type.value, trading_mode.value,
        )

        # Load data
        data = data_loader(engine.engine_type, trading_mode)
        if data.empty:
            logger.warning("No data for %s, skipping", engine.engine_type.value)
            return TrainingResult(
                engine_type=engine.engine_type,
                model_version=engine.model_version,
            )

        # Walk-forward splits
        splits = self._walk_forward_split(data, self.config.n_walk_forward_splits)

        best_result: Optional[TrainingResult] = None
        best_metric = -float("inf")

        for i, (train_idx, val_idx) in enumerate(splits):
            logger.info(
                "Walk-forward split %d/%d (train=%d, val=%d)",
                i + 1, len(splits), len(train_idx), len(val_idx),
            )

            train_data = data.iloc[train_idx]
            val_data = data.iloc[val_idx]

            # Start MLflow run
            run_name = f"{engine.engine_type.value}_{trading_mode.value}_split{i}"
            self.registry.start_run(
                engine.engine_type, run_name=run_name,
            )

            try:
                result = engine.train(train_data, val_data, trading_mode)
                self.registry.log_training_result(result)

                # Track best result by primary metric
                primary_metric = result.metrics.get(
                    "ensemble_accuracy",
                    result.metrics.get("val_accuracy", 0),
                )
                if primary_metric > best_metric:
                    best_metric = primary_metric
                    best_result = result

            except Exception:
                logger.exception("Training failed for split %d", i)
                self.registry.end_run(status="FAILED")
                continue

            self.registry.end_run()

        logger.info(
            "Training complete for %s. Best metric: %.4f",
            engine.engine_type.value, best_metric,
        )

        return best_result or TrainingResult(
            engine_type=engine.engine_type,
            model_version=engine.model_version,
        )

    async def train_all(
        self,
        engines: dict[EngineType, BaseEngine],
        data_loader: Callable,
        trading_mode: TradingMode,
    ) -> dict[EngineType, TrainingResult]:
        """
        Train all engines sequentially.

        Returns a dict of EngineType → TrainingResult.
        """
        results: dict[EngineType, TrainingResult] = {}
        for engine_type, engine in engines.items():
            if engine_type == EngineType.EXPLAINABLE_AI:
                logger.info("Skipping Explainability engine (meta-engine)")
                continue
            try:
                result = await self.train_engine(engine, data_loader, trading_mode)
                results[engine_type] = result
            except Exception:
                logger.exception("Failed to train %s", engine_type.value)

        logger.info("Trained %d/%d engines", len(results), len(engines))
        return results

    def _walk_forward_split(
        self,
        data: pd.DataFrame,
        n_splits: int,
    ) -> list[tuple[np.ndarray, np.ndarray]]:
        """
        Time-respecting walk-forward splits.

        Ensures training data is always temporally before validation.
        Each subsequent split uses a larger training window.

        Example with 5 splits on 1000 rows:
            Split 1: train[0:400], val[400:520]
            Split 2: train[0:520], val[520:640]
            Split 3: train[0:640], val[640:760]
            Split 4: train[0:760], val[760:880]
            Split 5: train[0:880], val[880:1000]
        """
        n = len(data)
        min_train = int(n * 0.4)  # Minimum 40% for first training set
        val_size = int(n * 0.12)  # ~12% validation per split

        splits = []
        for i in range(n_splits):
            train_end = min_train + i * val_size
            val_end = min(train_end + val_size, n)
            if train_end >= n or val_end > n:
                break

            train_idx = np.arange(0, train_end)
            val_idx = np.arange(train_end, val_end)
            splits.append((train_idx, val_idx))

        return splits
