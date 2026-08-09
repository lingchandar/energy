"""
QuantAlpha AI — Inference Service
===================================
High-level API for scoring stocks through the complete pipeline:
Specialist Engines → Fusion → Explainability → Recommendation.
"""

from __future__ import annotations

import asyncio
import logging
from datetime import date, datetime
from typing import Optional

from app.ml.core.base_engine import BaseEngine
from app.ml.core.types import (
    EngineOutput,
    EngineType,
    RecommendationOutput,
    TradingMode,
)
from app.ml.engines.prediction.engine import PredictionEngine
from app.ml.engines.explainability.engine import ExplainabilityEngine

logger = logging.getLogger(__name__)


class InferenceService:
    """
    Orchestrates the full scoring pipeline for stocks.

    Pipeline::

        1. Run all specialist engines in parallel (asyncio.gather)
        2. Pass scores to Fusion/Prediction engine → composite + zones
        3. Pass to Explainability engine → rationale
        4. Assemble RecommendationOutput

    Usage::

        service = InferenceService(
            engines={EngineType.FUNDAMENTAL: fundamental_engine, ...},
            fusion_engine=prediction_engine,
            xai_engine=explainability_engine,
        )

        recommendation = await service.score_stock(
            company_id="abc-123",
            target_date=date(2025, 1, 15),
            trading_mode=TradingMode.POSITION,
        )
    """

    def __init__(
        self,
        engines: dict[EngineType, BaseEngine],
        fusion_engine: PredictionEngine,
        xai_engine: ExplainabilityEngine,
    ):
        self.engines = engines
        self.fusion_engine = fusion_engine
        self.xai_engine = xai_engine

    async def score_stock(
        self,
        company_id: str,
        target_date: date,
        trading_mode: TradingMode,
        company_symbol: str = "",
        current_price: float = 0.0,
        atr: float = 0.0,
    ) -> RecommendationOutput:
        """
        Score a single stock through the complete pipeline.

        Parameters
        ----------
        company_id : str
            UUID of the company.
        target_date : date
            Date to score.
        trading_mode : TradingMode
            SWING / POSITION / LONG_TERM.
        company_symbol : str
            Ticker symbol for narration.
        current_price : float
            Current market price for zone computation.
        atr : float
            14-period ATR for zone computation.

        Returns
        -------
        RecommendationOutput
            Complete recommendation with scores, zones, and rationale.
        """
        logger.info(
            "Scoring %s (mode=%s, date=%s)",
            company_symbol or company_id[:8],
            trading_mode.value,
            target_date,
        )

        # Step 1: Run all specialist engines in parallel
        specialist_types = [
            et for et in self.engines
            if et not in (EngineType.PREDICTION, EngineType.EXPLAINABLE_AI)
        ]

        tasks = [
            self.engines[et].compute_score(company_id, target_date, trading_mode)
            for et in specialist_types
        ]
        results = await asyncio.gather(*tasks, return_exceptions=True)

        engine_scores: dict[EngineType, EngineOutput] = {}
        for et, result in zip(specialist_types, results):
            if isinstance(result, Exception):
                logger.warning("Engine %s failed: %s", et.value, result)
                # Use fallback
                engine_scores[et] = self.engines[et]._make_fallback_output(company_id)
            else:
                engine_scores[et] = result

        logger.info(
            "Specialist engines complete: %d/%d succeeded",
            sum(1 for r in results if not isinstance(r, Exception)),
            len(results),
        )

        # Step 2: Fusion
        fusion_output = await self.fusion_engine.compute_score(
            company_id=company_id,
            target_date=target_date,
            trading_mode=trading_mode,
            engine_scores=engine_scores,
            current_price=current_price,
            atr=atr,
        )

        # Extract recommendation from fusion metadata
        rec: Optional[RecommendationOutput] = fusion_output.metadata.get("recommendation")

        # Step 3: Explainability
        xai_output = await self.xai_engine.compute_score(
            company_id=company_id,
            target_date=target_date,
            trading_mode=trading_mode,
            company_symbol=company_symbol,
            composite_score=fusion_output.score,
            recommendation=fusion_output.signal.value if not rec else rec.recommendation.value,
            engine_scores=engine_scores,
            engine_weights=fusion_output.components,
            zones={
                "entry_price_low": rec.entry_price_low if rec else 0,
                "entry_price_high": rec.entry_price_high if rec else 0,
                "stop_loss": rec.stop_loss if rec else 0,
                "targets": rec.targets if rec else [],
            } if rec else None,
        )

        rationale = xai_output.metadata.get("rationale", "")

        # Step 4: Assemble final output
        if rec:
            # Update the recommendation with the generated rationale
            final = RecommendationOutput(
                company_id=rec.company_id,
                trading_mode=rec.trading_mode,
                composite_score=rec.composite_score,
                confidence_pct=rec.confidence_pct,
                recommendation=rec.recommendation,
                entry_price_low=rec.entry_price_low,
                entry_price_high=rec.entry_price_high,
                stop_loss=rec.stop_loss,
                targets=rec.targets,
                risk_reward_ratio=rec.risk_reward_ratio,
                expected_holding_days=rec.expected_holding_days,
                rationale=rationale,
                engine_weights=rec.engine_weights,
                engine_scores=rec.engine_scores,
                prediction=rec.prediction,
            )
        else:
            from app.ml.core.config import DEFAULT_HOLDING_DAYS
            final = RecommendationOutput(
                company_id=company_id,
                trading_mode=trading_mode,
                composite_score=fusion_output.score,
                confidence_pct=fusion_output.confidence * 100,
                recommendation=self.fusion_engine._score_to_recommendation(fusion_output.score),
                entry_price_low=current_price,
                entry_price_high=current_price,
                stop_loss=0.0,
                targets=[],
                risk_reward_ratio=0.0,
                expected_holding_days=DEFAULT_HOLDING_DAYS[trading_mode],
                rationale=rationale,
                engine_weights=fusion_output.components,
                engine_scores={k.value: v for k, v in engine_scores.items()},
            )

        logger.info(
            "Scored %s: %.0f/100 (%s) — %s",
            company_symbol or company_id[:8],
            final.composite_score,
            final.recommendation.value,
            trading_mode.value,
        )

        return final

    async def score_universe(
        self,
        company_ids: list[str],
        target_date: date,
        trading_mode: TradingMode,
        max_concurrent: int = 10,
    ) -> list[RecommendationOutput]:
        """
        Score all companies in the universe with concurrency control.

        Parameters
        ----------
        company_ids : list[str]
            List of company UUIDs to score.
        target_date : date
            Date to score.
        trading_mode : TradingMode
            Trading mode.
        max_concurrent : int
            Maximum concurrent scoring tasks.
        """
        semaphore = asyncio.Semaphore(max_concurrent)
        results: list[RecommendationOutput] = []

        async def _score_one(cid: str) -> Optional[RecommendationOutput]:
            async with semaphore:
                try:
                    return await self.score_stock(
                        company_id=cid,
                        target_date=target_date,
                        trading_mode=trading_mode,
                    )
                except Exception:
                    logger.exception("Failed to score %s", cid)
                    return None

        logger.info(
            "Scoring universe: %d companies (mode=%s, concurrency=%d)",
            len(company_ids), trading_mode.value, max_concurrent,
        )

        tasks = [_score_one(cid) for cid in company_ids]
        outputs = await asyncio.gather(*tasks)

        results = [r for r in outputs if r is not None]
        logger.info(
            "Universe scoring complete: %d/%d succeeded",
            len(results), len(company_ids),
        )

        # Sort by composite score descending (best first)
        results.sort(key=lambda r: r.composite_score, reverse=True)
        return results
