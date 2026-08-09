"""
QuantAlpha AI — Optuna Hyperparameter Tuner
=============================================
Engine-agnostic hyperparameter optimisation wrapper using Optuna.
Supports XGBoost, LightGBM, CatBoost, and PyTorch models with
pruning, cross-validation, and walk-forward splits.
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from typing import Any, Callable, Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)

# Optuna is an optional dependency
try:
    import optuna
    from optuna.pruners import MedianPruner
    from optuna.samplers import TPESampler
    OPTUNA_AVAILABLE = True
except ImportError:
    optuna = None  # type: ignore[assignment]
    OPTUNA_AVAILABLE = False
    logger.warning("Optuna not installed. Hyperparameter tuning disabled.")


@dataclass
class SearchSpace:
    """
    Defines the hyperparameter search space for an engine.

    Each entry maps a parameter name to a tuple of
    (suggest_type, *args):
      - ("int", low, high)
      - ("float", low, high, log=False)
      - ("categorical", [choices])
      - ("loguniform", low, high)

    Example::

        space = SearchSpace(params={
            "n_estimators": ("int", 100, 1000),
            "max_depth": ("int", 3, 10),
            "learning_rate": ("loguniform", 1e-4, 0.3),
            "subsample": ("float", 0.5, 1.0),
            "colsample_bytree": ("float", 0.5, 1.0),
        })
    """

    params: dict[str, tuple] = field(default_factory=dict)


# ───────────────────────────────────────────────────────────────────────
# Pre-built search spaces for common model types
# ───────────────────────────────────────────────────────────────────────

XGBOOST_SEARCH_SPACE = SearchSpace(params={
    "n_estimators": ("int", 100, 1500),
    "max_depth": ("int", 3, 10),
    "learning_rate": ("loguniform", 1e-4, 0.3),
    "subsample": ("float", 0.5, 1.0),
    "colsample_bytree": ("float", 0.3, 1.0),
    "reg_alpha": ("loguniform", 1e-3, 10.0),
    "reg_lambda": ("loguniform", 1e-3, 10.0),
    "min_child_weight": ("int", 1, 10),
    "gamma": ("loguniform", 1e-4, 1.0),
})

LIGHTGBM_SEARCH_SPACE = SearchSpace(params={
    "n_estimators": ("int", 100, 1500),
    "num_leaves": ("int", 15, 255),
    "max_depth": ("int", -1, 15),
    "learning_rate": ("loguniform", 1e-4, 0.3),
    "subsample": ("float", 0.5, 1.0),
    "colsample_bytree": ("float", 0.3, 1.0),
    "reg_alpha": ("loguniform", 1e-3, 10.0),
    "reg_lambda": ("loguniform", 1e-3, 10.0),
    "min_child_samples": ("int", 5, 100),
})

CATBOOST_SEARCH_SPACE = SearchSpace(params={
    "iterations": ("int", 100, 1500),
    "depth": ("int", 3, 10),
    "learning_rate": ("loguniform", 1e-4, 0.3),
    "l2_leaf_reg": ("loguniform", 1e-2, 10.0),
    "bagging_temperature": ("float", 0.0, 1.0),
    "random_strength": ("float", 0.0, 1.0),
})

TRANSFORMER_SEARCH_SPACE = SearchSpace(params={
    "d_model": ("categorical", [64, 128, 256]),
    "n_heads": ("categorical", [4, 8]),
    "n_encoder_layers": ("int", 2, 6),
    "d_ff": ("categorical", [256, 512, 1024]),
    "dropout": ("float", 0.05, 0.3),
    "learning_rate": ("loguniform", 1e-5, 1e-3),
    "weight_decay": ("loguniform", 1e-6, 1e-3),
    "batch_size": ("categorical", [32, 64, 128]),
})

LSTM_SEARCH_SPACE = SearchSpace(params={
    "hidden_size": ("categorical", [64, 128, 256]),
    "num_layers": ("int", 1, 3),
    "dropout": ("float", 0.1, 0.5),
    "learning_rate": ("loguniform", 1e-4, 1e-2),
    "weight_decay": ("loguniform", 1e-6, 1e-3),
    "batch_size": ("categorical", [64, 128, 256]),
})


class HyperparameterTuner:
    """
    Optuna-based hyperparameter tuner.

    Usage::

        tuner = HyperparameterTuner(
            n_trials=100,
            timeout_seconds=3600,
        )

        best_params = tuner.optimize(
            objective_fn=my_objective,
            search_space=XGBOOST_SEARCH_SPACE,
            direction="minimize",  # for loss metrics
        )
    """

    def __init__(
        self,
        n_trials: int = 100,
        timeout_seconds: int = 3600,
        seed: int = 42,
        pruning: bool = True,
    ):
        self.n_trials = n_trials
        self.timeout_seconds = timeout_seconds
        self.seed = seed
        self.pruning = pruning

    def optimize(
        self,
        objective_fn: Callable,
        search_space: SearchSpace,
        direction: str = "minimize",
        study_name: Optional[str] = None,
    ) -> dict[str, Any]:
        """
        Run hyperparameter optimisation.

        Parameters
        ----------
        objective_fn : Callable
            Function that takes ``(trial, params) -> float``.
            Must return the metric to optimise.
        search_space : SearchSpace
            Parameter definitions.
        direction : str
            "minimize" or "maximize".
        study_name : str, optional
            Name for the Optuna study.

        Returns
        -------
        dict[str, Any]
            Best hyperparameters found.
        """
        if not OPTUNA_AVAILABLE:
            logger.warning("Optuna unavailable, returning empty params")
            return {}

        sampler = TPESampler(seed=self.seed)
        pruner = MedianPruner() if self.pruning else optuna.pruners.NopPruner()

        study = optuna.create_study(
            study_name=study_name,
            direction=direction,
            sampler=sampler,
            pruner=pruner,
        )

        def wrapped_objective(trial: optuna.Trial) -> float:
            params = self._suggest_params(trial, search_space)
            return objective_fn(trial, params)

        study.optimize(
            wrapped_objective,
            n_trials=self.n_trials,
            timeout=self.timeout_seconds,
            show_progress_bar=True,
        )

        logger.info(
            "Optuna optimisation complete. Best value: %.6f",
            study.best_value,
        )
        logger.info("Best params: %s", study.best_params)

        self._last_study = study
        return study.best_params

    @property
    def last_study(self) -> Optional[Any]:
        """Access the last Optuna study for inspection."""
        return getattr(self, "_last_study", None)

    @staticmethod
    def _suggest_params(
        trial: Any,
        search_space: SearchSpace,
    ) -> dict[str, Any]:
        """Convert SearchSpace definitions into Optuna suggestions."""
        params = {}
        for name, spec in search_space.params.items():
            suggest_type = spec[0]

            if suggest_type == "int":
                params[name] = trial.suggest_int(name, spec[1], spec[2])
            elif suggest_type == "float":
                log = spec[3] if len(spec) > 3 else False
                params[name] = trial.suggest_float(
                    name, spec[1], spec[2], log=log,
                )
            elif suggest_type == "loguniform":
                params[name] = trial.suggest_float(
                    name, spec[1], spec[2], log=True,
                )
            elif suggest_type == "categorical":
                params[name] = trial.suggest_categorical(name, spec[1])
            else:
                raise ValueError(f"Unknown suggest type: {suggest_type}")

        return params
