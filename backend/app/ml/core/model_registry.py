"""
QuantAlpha AI — MLflow Model Registry Wrapper
===============================================
Thin wrapper around MLflow for experiment tracking, model logging,
and model lifecycle management (staging → production).
"""

from __future__ import annotations

import logging
from dataclasses import asdict
from pathlib import Path
from typing import Any, Optional

from app.ml.core.types import EngineType, TrainingResult

logger = logging.getLogger(__name__)

# MLflow is an optional dependency — import lazily to avoid hard failures
# if MLflow isn't installed yet (e.g., during schema-only development).
try:
    import mlflow
    import mlflow.sklearn
    import mlflow.pytorch
    MLFLOW_AVAILABLE = True
except ImportError:
    mlflow = None  # type: ignore[assignment]
    MLFLOW_AVAILABLE = False
    logger.warning("MLflow not installed. Model tracking disabled.")


class ModelRegistry:
    """
    MLflow-backed model registry for QuantAlpha engines.

    Provides a simplified API for:
    * Logging training runs (params, metrics, artifacts).
    * Registering models with a standardised naming convention.
    * Loading the latest production model for an engine.
    * Promoting models through staging → production.

    Naming convention: ``quantalpha-{engine_type}``
    Example: ``quantalpha-FUNDAMENTAL``, ``quantalpha-TECHNICAL``

    Usage::

        registry = ModelRegistry(tracking_uri="mlruns")
        registry.start_run(EngineType.FUNDAMENTAL, "experiment_1")
        registry.log_params({"n_estimators": 500, ...})
        registry.log_metrics({"rmse": 0.12, "accuracy": 0.74})
        registry.log_model(model, "xgboost")
        registry.end_run()
    """

    def __init__(
        self,
        tracking_uri: str = "mlruns",
        experiment_prefix: str = "quantalpha",
    ):
        self._tracking_uri = tracking_uri
        self._prefix = experiment_prefix
        self._active_run = None

        if MLFLOW_AVAILABLE:
            mlflow.set_tracking_uri(tracking_uri)
            logger.info("MLflow tracking URI: %s", tracking_uri)

    # ─── Experiment & Run Management ──────────────────────────────────

    def start_run(
        self,
        engine_type: EngineType,
        run_name: Optional[str] = None,
        tags: Optional[dict[str, str]] = None,
    ) -> Optional[str]:
        """
        Start a new MLflow run for the given engine.

        Returns the run_id, or None if MLflow is unavailable.
        """
        if not MLFLOW_AVAILABLE:
            return None

        experiment_name = f"{self._prefix}-{engine_type.value}"
        mlflow.set_experiment(experiment_name)

        self._active_run = mlflow.start_run(
            run_name=run_name,
            tags={"engine_type": engine_type.value, **(tags or {})},
        )
        logger.info(
            "Started MLflow run %s for %s",
            self._active_run.info.run_id,
            engine_type.value,
        )
        return self._active_run.info.run_id

    def end_run(self, status: str = "FINISHED") -> None:
        """End the active MLflow run."""
        if MLFLOW_AVAILABLE and self._active_run:
            mlflow.end_run(status=status)
            self._active_run = None

    # ─── Logging ──────────────────────────────────────────────────────

    def log_params(self, params: dict[str, Any]) -> None:
        """Log hyperparameters to the active run."""
        if MLFLOW_AVAILABLE and self._active_run:
            # MLflow params must be strings; convert complex types
            clean = {k: str(v) for k, v in params.items()}
            mlflow.log_params(clean)

    def log_metrics(
        self,
        metrics: dict[str, float],
        step: Optional[int] = None,
    ) -> None:
        """Log metrics to the active run."""
        if MLFLOW_AVAILABLE and self._active_run:
            mlflow.log_metrics(metrics, step=step)

    def log_model(
        self,
        model: Any,
        artifact_name: str,
        framework: str = "sklearn",
    ) -> Optional[str]:
        """
        Log a trained model as an MLflow artifact.

        Parameters
        ----------
        model : Any
            The trained model object.
        artifact_name : str
            Name for the artifact (e.g., "xgboost", "transformer").
        framework : str
            One of: "sklearn", "pytorch", "custom".

        Returns
        -------
        str or None
            The artifact URI, or None if MLflow is unavailable.
        """
        if not MLFLOW_AVAILABLE or not self._active_run:
            return None

        if framework == "sklearn":
            info = mlflow.sklearn.log_model(model, artifact_name)
        elif framework == "pytorch":
            info = mlflow.pytorch.log_model(model, artifact_name)
        else:
            # Custom serialisation — save to temp dir and log
            mlflow.log_artifact(str(model), artifact_name)
            return None

        return info.model_uri

    def log_training_result(self, result: TrainingResult) -> None:
        """Log a complete TrainingResult to the active run."""
        self.log_params(result.params)
        self.log_metrics(result.metrics)
        self.log_params({
            "model_version": result.model_version,
            "training_samples": result.training_samples,
            "validation_samples": result.validation_samples,
            "training_duration_s": result.training_duration_seconds,
        })

    # ─── Model Loading ────────────────────────────────────────────────

    def load_latest_model(
        self,
        engine_type: EngineType,
        stage: str = "Production",
        framework: str = "sklearn",
    ) -> Optional[Any]:
        """
        Load the latest model for an engine from the registry.

        Parameters
        ----------
        engine_type : EngineType
            The engine whose model to load.
        stage : str
            Model stage: "Production", "Staging", or "None".
        framework : str
            "sklearn" or "pytorch".

        Returns
        -------
        The loaded model object, or None.
        """
        if not MLFLOW_AVAILABLE:
            logger.warning("MLflow unavailable, cannot load model")
            return None

        model_name = f"{self._prefix}-{engine_type.value}"
        try:
            model_uri = f"models:/{model_name}/{stage}"
            if framework == "sklearn":
                return mlflow.sklearn.load_model(model_uri)
            elif framework == "pytorch":
                return mlflow.pytorch.load_model(model_uri)
        except Exception:
            logger.warning(
                "No %s model found for %s", stage, engine_type.value,
            )
            return None

    # ─── Model Promotion ──────────────────────────────────────────────

    def promote_model(
        self,
        engine_type: EngineType,
        version: int,
        target_stage: str = "Production",
    ) -> bool:
        """
        Transition a model version to a new stage.

        Parameters
        ----------
        engine_type : EngineType
            The engine whose model to promote.
        version : int
            The model version number.
        target_stage : str
            Target stage: "Staging" or "Production".

        Returns
        -------
        bool
            True if promotion succeeded.
        """
        if not MLFLOW_AVAILABLE:
            return False

        model_name = f"{self._prefix}-{engine_type.value}"
        try:
            client = mlflow.tracking.MlflowClient()
            client.transition_model_version_stage(
                name=model_name,
                version=str(version),
                stage=target_stage,
            )
            logger.info(
                "Promoted %s v%d to %s",
                model_name, version, target_stage,
            )
            return True
        except Exception:
            logger.exception("Failed to promote model")
            return False

    def get_model_metrics(
        self,
        engine_type: EngineType,
        n_runs: int = 5,
    ) -> list[dict]:
        """
        Retrieve metrics from the last N training runs for an engine.

        Returns a list of dicts with run_id, metrics, params, start_time.
        """
        if not MLFLOW_AVAILABLE:
            return []

        experiment_name = f"{self._prefix}-{engine_type.value}"
        try:
            experiment = mlflow.get_experiment_by_name(experiment_name)
            if not experiment:
                return []

            runs = mlflow.search_runs(
                experiment_ids=[experiment.experiment_id],
                max_results=n_runs,
                order_by=["start_time DESC"],
            )
            return runs.to_dict("records") if not runs.empty else []
        except Exception:
            logger.exception("Failed to retrieve model metrics")
            return []
