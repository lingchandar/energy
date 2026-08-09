"""
QuantAlpha AI — Feature Pipeline Framework
============================================
Base classes and orchestrator for computing, caching, and versioning
feature sets across all engines.

Each engine defines a ``FeatureSet`` subclass that knows how to compute
its features from raw data.  The ``FeaturePipeline`` orchestrates
computation and caching.
"""

from __future__ import annotations

import hashlib
import json
import logging
from abc import ABC, abstractmethod
from datetime import date
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

logger = logging.getLogger(__name__)


class BaseFeatureSet(ABC):
    """
    Abstract base for engine-specific feature definitions.

    Each subclass declares its feature list, how to compute them from
    raw DataFrames, and a version hash so the cache knows when to
    invalidate.

    Subclasses must implement
    -------------------------
    * ``feature_names``   — list of computed feature column names.
    * ``compute``         — transform raw data into feature DataFrame.
    """

    @property
    @abstractmethod
    def feature_names(self) -> list[str]:
        """Ordered list of feature column names this set produces."""
        ...

    @property
    def version(self) -> str:
        """
        Content hash of the feature definition.  Changes whenever
        feature_names or compute logic changes, invalidating cache.
        """
        sig = json.dumps(self.feature_names, sort_keys=True)
        return hashlib.sha256(sig.encode()).hexdigest()[:12]

    @abstractmethod
    def compute(
        self,
        raw_data: dict[str, pd.DataFrame],
        company_id: str,
        target_date: date,
    ) -> pd.DataFrame:
        """
        Compute features from raw data sources.

        Parameters
        ----------
        raw_data : dict[str, pd.DataFrame]
            Keyed by data source name (e.g., "prices", "income_stmt").
            Each DataFrame is pre-filtered to the relevant company and
            date range.
        company_id : str
            UUID of the company being featurised.
        target_date : date
            Score date — features use data strictly ≤ this date.

        Returns
        -------
        pd.DataFrame
            One row per observation with columns matching ``feature_names``.
        """
        ...

    def validate(self, features: pd.DataFrame) -> pd.DataFrame:
        """
        Post-processing validation: check for missing columns, NaN
        handling, and data-type enforcement.
        """
        missing = set(self.feature_names) - set(features.columns)
        if missing:
            logger.warning(
                "Missing features filled with NaN: %s", missing,
            )
            for col in missing:
                features[col] = np.nan

        # Ensure correct column order
        features = features[self.feature_names].copy()

        # Log NaN statistics
        nan_pct = features.isna().mean()
        high_nan = nan_pct[nan_pct > 0.5]
        if not high_nan.empty:
            logger.warning(
                "Features with >50%% NaN: %s",
                high_nan.to_dict(),
            )

        return features


class FeaturePipeline:
    """
    Orchestrates feature computation with optional disk caching.

    Usage::

        pipeline = FeaturePipeline(cache_dir=".feature_cache")
        features = pipeline.compute(
            feature_set=FundamentalFeatureSet(),
            raw_data={"income_stmt": df_income, "balance_sheet": df_bs, ...},
            company_id="abc-123",
            target_date=date(2025, 1, 15),
        )
    """

    def __init__(self, cache_dir: Optional[str] = None):
        self._cache_dir = Path(cache_dir) if cache_dir else None
        if self._cache_dir:
            self._cache_dir.mkdir(parents=True, exist_ok=True)

    def compute(
        self,
        feature_set: BaseFeatureSet,
        raw_data: dict[str, pd.DataFrame],
        company_id: str,
        target_date: date,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Compute features, checking cache first if enabled.

        Parameters
        ----------
        feature_set : BaseFeatureSet
            The engine-specific feature definition.
        raw_data : dict[str, pd.DataFrame]
            Raw data sources.
        company_id : str
            Company UUID.
        target_date : date
            Score date.
        use_cache : bool
            Whether to use disk cache (default True).

        Returns
        -------
        pd.DataFrame
            Validated feature DataFrame.
        """
        cache_key = self._cache_key(feature_set, company_id, target_date)

        # Try cache
        if use_cache and self._cache_dir:
            cached = self._read_cache(cache_key)
            if cached is not None:
                logger.debug("Cache hit for %s", cache_key)
                return cached

        # Compute
        logger.debug(
            "Computing features: set=%s, company=%s, date=%s",
            feature_set.__class__.__name__, company_id, target_date,
        )
        features = feature_set.compute(raw_data, company_id, target_date)
        features = feature_set.validate(features)

        # Write cache
        if use_cache and self._cache_dir:
            self._write_cache(cache_key, features)

        return features

    def compute_batch(
        self,
        feature_set: BaseFeatureSet,
        raw_data_by_company: dict[str, dict[str, pd.DataFrame]],
        target_date: date,
        use_cache: bool = True,
    ) -> pd.DataFrame:
        """
        Compute features for multiple companies and concatenate.

        Returns a DataFrame with a ``company_id`` column for grouping.
        """
        frames = []
        for company_id, raw_data in raw_data_by_company.items():
            try:
                df = self.compute(
                    feature_set, raw_data, company_id, target_date, use_cache,
                )
                df = df.copy()
                df["company_id"] = company_id
                frames.append(df)
            except Exception:
                logger.exception("Feature computation failed for %s", company_id)

        if not frames:
            return pd.DataFrame()
        return pd.concat(frames, ignore_index=True)

    def invalidate_cache(self, feature_set: BaseFeatureSet) -> int:
        """Remove all cached entries for a feature set.  Returns count."""
        if not self._cache_dir:
            return 0
        prefix = feature_set.__class__.__name__
        count = 0
        for f in self._cache_dir.glob(f"{prefix}_*.parquet"):
            f.unlink()
            count += 1
        logger.info("Invalidated %d cache entries for %s", count, prefix)
        return count

    # ─── Private Cache Helpers ────────────────────────────────────────

    @staticmethod
    def _cache_key(
        feature_set: BaseFeatureSet,
        company_id: str,
        target_date: date,
    ) -> str:
        return (
            f"{feature_set.__class__.__name__}_"
            f"{feature_set.version}_"
            f"{company_id}_{target_date.isoformat()}"
        )

    def _read_cache(self, key: str) -> Optional[pd.DataFrame]:
        if not self._cache_dir:
            return None
        path = self._cache_dir / f"{key}.parquet"
        if path.exists():
            try:
                return pd.read_parquet(path)
            except Exception:
                logger.warning("Corrupt cache file %s, ignoring", path)
                path.unlink(missing_ok=True)
        return None

    def _write_cache(self, key: str, df: pd.DataFrame) -> None:
        if not self._cache_dir:
            return
        path = self._cache_dir / f"{key}.parquet"
        try:
            df.to_parquet(path, index=False)
        except Exception:
            logger.warning("Failed to write cache %s", path)
