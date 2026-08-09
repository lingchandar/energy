"""
QuantAlpha AI — Fundamental Engine
====================================
XGBoost + LightGBM + CatBoost ensemble on 48 financial ratios.

Training target: forward N-day return bucketed into quintiles.
Inference: weighted average of the 3 models' quintile probabilities,
mapped to a 0–100 score.
"""

from __future__ import annotations

import logging
import time
from datetime import date, datetime
from typing import Optional

import numpy as np
import pandas as pd

from app.ml.core.base_engine import BaseEngine
from app.ml.core.feature_pipeline import FeaturePipeline
from app.ml.core.types import EngineOutput, EngineType, TradingMode, TrainingResult
from app.ml.engines.fundamental.config import FundamentalEngineConfig
from app.ml.engines.fundamental.features import FundamentalFeatureSet

logger = logging.getLogger(__name__)

# Optional dependencies — graceful fallback if not installed
try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except ImportError:
    xgb = None  # type: ignore[assignment]
    XGB_AVAILABLE = False

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except ImportError:
    lgb = None  # type: ignore[assignment]
    LGB_AVAILABLE = False

try:
    import catboost as cb
    CB_AVAILABLE = True
except ImportError:
    cb = None  # type: ignore[assignment]
    CB_AVAILABLE = False


class FundamentalEngine(BaseEngine):
    """
    Fundamental analysis engine using a gradient-boosted tree ensemble.

    Architecture::

        48 financial ratios
             ↓
        ┌──────────┬──────────┬──────────┐
        │ XGBoost  │ LightGBM │ CatBoost │
        │  (0.40)  │  (0.35)  │  (0.25)  │
        └────┬─────┴────┬─────┴────┬─────┘
             └───── Weighted Avg ──┘
                       ↓
             Score 0-100 + confidence

    Each model predicts a probability distribution over 5 quintiles
    (Q0=worst → Q4=best forward return).  The score is:

        score = Σ (quintile_probability × quintile_midpoint) × 25

    So a stock predicted to be in Q4 (top quintile) gets ~90-100,
    while Q0 gets ~0-10.
    """

    def __init__(
        self,
        model_version: str = "v0.1.0",
        config: Optional[FundamentalEngineConfig] = None,
    ):
        super().__init__(
            engine_type=EngineType.FUNDAMENTAL,
            model_version=model_version,
        )
        self.config = config or FundamentalEngineConfig()
        self.feature_set = FundamentalFeatureSet()
        self.pipeline = FeaturePipeline(cache_dir=".feature_cache/fundamental")

        # Model holders
        self._xgb_model: Optional[object] = None
        self._lgb_model: Optional[object] = None
        self._cat_model: Optional[object] = None

    # ─── Training ─────────────────────────────────────────────────────

    def train(
        self,
        training_data: pd.DataFrame,
        validation_data: pd.DataFrame,
        trading_mode: TradingMode,
    ) -> TrainingResult:
        """
        Train the 3-model ensemble on financial ratio features.

        Parameters
        ----------
        training_data : pd.DataFrame
            Must contain all feature columns from ``FundamentalFeatureSet``
            plus a ``forward_return`` column (float, percentage).
        validation_data : pd.DataFrame
            Same schema, temporally after training_data.
        trading_mode : TradingMode
            Determines forward-return horizon used for target generation.

        Returns
        -------
        TrainingResult
        """
        start_time = time.time()
        feature_cols = self.config.all_feature_names

        # Create quintile targets from forward_return
        training_data = training_data.copy()
        validation_data = validation_data.copy()
        training_data["target"] = pd.qcut(
            training_data["forward_return"],
            q=self.config.n_quintiles,
            labels=False,
            duplicates="drop",
        )
        # Use training quintile boundaries for validation
        _, bins = pd.qcut(
            training_data["forward_return"],
            q=self.config.n_quintiles,
            retbins=True,
            duplicates="drop",
        )
        validation_data["target"] = pd.cut(
            validation_data["forward_return"],
            bins=bins,
            labels=False,
            include_lowest=True,
        )

        X_train = training_data[feature_cols].fillna(0)
        y_train = training_data["target"].fillna(2).astype(int)
        X_val = validation_data[feature_cols].fillna(0)
        y_val = validation_data["target"].fillna(2).astype(int)

        metrics: dict[str, float] = {}

        # --- XGBoost ---
        if XGB_AVAILABLE:
            logger.info("Training XGBoost...")
            self._xgb_model = xgb.XGBClassifier(
                n_estimators=500,
                max_depth=6,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multi:softprob",
                num_class=self.config.n_quintiles,
                eval_metric="mlogloss",
                early_stopping_rounds=50,
                random_state=42,
                n_jobs=-1,
            )
            self._xgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                verbose=False,
            )
            xgb_acc = (self._xgb_model.predict(X_val) == y_val).mean()
            metrics["xgb_accuracy"] = float(xgb_acc)
            logger.info("XGBoost validation accuracy: %.4f", xgb_acc)

        # --- LightGBM ---
        if LGB_AVAILABLE:
            logger.info("Training LightGBM...")
            self._lgb_model = lgb.LGBMClassifier(
                n_estimators=500,
                num_leaves=63,
                learning_rate=0.05,
                subsample=0.8,
                colsample_bytree=0.8,
                objective="multiclass",
                num_class=self.config.n_quintiles,
                random_state=42,
                n_jobs=-1,
                verbose=-1,
            )
            self._lgb_model.fit(
                X_train, y_train,
                eval_set=[(X_val, y_val)],
                callbacks=[lgb.early_stopping(50, verbose=False)],
            )
            lgb_acc = (self._lgb_model.predict(X_val) == y_val).mean()
            metrics["lgb_accuracy"] = float(lgb_acc)
            logger.info("LightGBM validation accuracy: %.4f", lgb_acc)

        # --- CatBoost ---
        if CB_AVAILABLE:
            logger.info("Training CatBoost...")
            self._cat_model = cb.CatBoostClassifier(
                iterations=500,
                depth=6,
                learning_rate=0.05,
                loss_function="MultiClass",
                classes_count=self.config.n_quintiles,
                random_seed=42,
                verbose=0,
                early_stopping_rounds=50,
            )
            self._cat_model.fit(
                X_train, y_train,
                eval_set=(X_val, y_val),
            )
            cat_acc = (self._cat_model.predict(X_val).flatten().astype(int) == y_val).mean()
            metrics["cat_accuracy"] = float(cat_acc)
            logger.info("CatBoost validation accuracy: %.4f", cat_acc)

        self._is_trained = True
        duration = time.time() - start_time

        # Ensemble accuracy
        ensemble_preds = self._ensemble_predict(X_val)
        if ensemble_preds is not None:
            ens_acc = (ensemble_preds == y_val).mean()
            metrics["ensemble_accuracy"] = float(ens_acc)
            logger.info("Ensemble validation accuracy: %.4f", ens_acc)

        return TrainingResult(
            engine_type=self.engine_type,
            model_version=self.model_version,
            metrics=metrics,
            params={
                "n_quintiles": self.config.n_quintiles,
                "target_horizon": self.config.target_horizons[trading_mode],
                "trading_mode": trading_mode.value,
            },
            training_samples=len(X_train),
            validation_samples=len(X_val),
            training_duration_seconds=duration,
        )

    # ─── Inference ────────────────────────────────────────────────────

    async def compute_score(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
    ) -> EngineOutput:
        """
        Score a single company based on its financial ratios.

        If the model is not trained, returns feature-based heuristic
        score using Piotroski F-Score and Altman Z-Score.
        """
        try:
            # Compute features
            features = self.pipeline.compute(
                feature_set=self.feature_set,
                raw_data={},  # In production, DataLoader populates this
                company_id=company_id,
                target_date=target_date,
            )

            if not self._is_trained:
                return self._heuristic_score(company_id, features)

            # Model inference
            X = features[self.config.all_feature_names].fillna(0)
            score, confidence, components = self._ensemble_score(X)

            return self._make_output(
                company_id=company_id,
                score=score,
                confidence=confidence,
                components=components,
            )

        except Exception:
            logger.exception("Fundamental scoring failed for %s", company_id)
            return self._make_fallback_output(company_id)

    def _ensemble_score(
        self, X: pd.DataFrame,
    ) -> tuple[float, float, dict]:
        """
        Run inference through all available models and blend.

        Returns (score, confidence, components).
        """
        weights = self.config.model_weights
        probs_list: list[tuple[str, float, np.ndarray]] = []

        if self._xgb_model and XGB_AVAILABLE:
            p = self._xgb_model.predict_proba(X)[0]
            probs_list.append(("xgboost", weights["xgboost"], p))

        if self._lgb_model and LGB_AVAILABLE:
            p = self._lgb_model.predict_proba(X)[0]
            probs_list.append(("lightgbm", weights["lightgbm"], p))

        if self._cat_model and CB_AVAILABLE:
            p = self._cat_model.predict_proba(X)[0]
            probs_list.append(("catboost", weights["catboost"], p))

        if not probs_list:
            return 50.0, 0.0, {"error": "no_models_available"}

        # Weighted average of probability distributions
        total_weight = sum(w for _, w, _ in probs_list)
        avg_probs = np.zeros(self.config.n_quintiles)
        for _, w, p in probs_list:
            avg_probs += (w / total_weight) * p

        # Score: weighted sum of quintile midpoints scaled to 0-100
        n_q = self.config.n_quintiles
        midpoints = np.array([(i + 0.5) / n_q for i in range(n_q)])
        score = float(np.dot(avg_probs, midpoints) * 100)

        # Confidence: 1 − normalized entropy (max entropy = uniform)
        entropy = -np.sum(avg_probs * np.log(avg_probs + 1e-10))
        max_entropy = np.log(n_q)
        confidence = float(1 - entropy / max_entropy)

        # Component breakdown
        components = {}
        for name, _, p in probs_list:
            model_score = float(np.dot(p, midpoints) * 100)
            components[f"{name}_score"] = round(model_score, 2)
        components["quintile_probs"] = avg_probs.tolist()

        return score, confidence, components

    def _ensemble_predict(self, X: pd.DataFrame) -> Optional[np.ndarray]:
        """Get hard predictions from the ensemble (for accuracy calc)."""
        weights = self.config.model_weights
        probs_sum = np.zeros((len(X), self.config.n_quintiles))
        total_weight = 0.0

        if self._xgb_model and XGB_AVAILABLE:
            probs_sum += weights["xgboost"] * self._xgb_model.predict_proba(X)
            total_weight += weights["xgboost"]
        if self._lgb_model and LGB_AVAILABLE:
            probs_sum += weights["lightgbm"] * self._lgb_model.predict_proba(X)
            total_weight += weights["lightgbm"]
        if self._cat_model and CB_AVAILABLE:
            probs_sum += weights["catboost"] * self._cat_model.predict_proba(X)
            total_weight += weights["catboost"]

        if total_weight == 0:
            return None
        return np.argmax(probs_sum / total_weight, axis=1)

    def _heuristic_score(
        self, company_id: str, features: pd.DataFrame,
    ) -> EngineOutput:
        """Fallback scoring using Piotroski + Altman when model isn't trained."""
        row = features.iloc[0] if not features.empty else pd.Series(dtype=float)
        piotroski = row.get("piotroski_f_score", 4.5)
        altman = row.get("altman_z_score", 1.8)

        # Piotroski: 0-9 → 0-50 contribution
        p_score = (piotroski / 9) * 50

        # Altman Z: <1.1 distress, >2.6 safe → 0-50 contribution
        if altman < 1.1:
            z_score = 0
        elif altman > 2.6:
            z_score = 50
        else:
            z_score = ((altman - 1.1) / 1.5) * 50

        score = p_score + z_score
        return self._make_output(
            company_id=company_id,
            score=score,
            confidence=0.3,  # Low confidence for heuristic
            components={
                "method": "heuristic",
                "piotroski_f_score": float(piotroski),
                "altman_z_score": float(altman),
            },
        )

    # ─── Feature Importance ───────────────────────────────────────────

    def get_feature_importance(self) -> dict[str, float]:
        """Weighted-average feature importance from all 3 models."""
        if not self._is_trained:
            return {}

        weights = self.config.model_weights
        importance: dict[str, float] = {}
        total_weight = 0.0

        if self._xgb_model and XGB_AVAILABLE:
            imp = self._xgb_model.feature_importances_
            names = self.config.all_feature_names
            for n, v in zip(names, imp):
                importance[n] = importance.get(n, 0) + weights["xgboost"] * v
            total_weight += weights["xgboost"]

        if self._lgb_model and LGB_AVAILABLE:
            imp = self._lgb_model.feature_importances_
            names = self.config.all_feature_names
            for n, v in zip(names, imp):
                importance[n] = importance.get(n, 0) + weights["lightgbm"] * v
            total_weight += weights["lightgbm"]

        if self._cat_model and CB_AVAILABLE:
            imp = self._cat_model.feature_importances_
            names = self.config.all_feature_names
            for n, v in zip(names, imp):
                importance[n] = importance.get(n, 0) + weights["catboost"] * v
            total_weight += weights["catboost"]

        if total_weight > 0:
            importance = {k: v / total_weight for k, v in importance.items()}

        return dict(sorted(importance.items(), key=lambda x: -x[1]))
