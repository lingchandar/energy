"""
QuantAlpha AI — Explanation Narrator
======================================
Converts SHAP attributions and engine scores into human-readable
natural-language explanations.

Includes:
* ``LLMProvider`` ABC — plug in any LLM backend (OpenAI, Gemini, local).
* ``TemplateNarrator`` — rule-based fallback that works immediately
  without any LLM dependency.
"""

from __future__ import annotations

import logging
from abc import ABC, abstractmethod

logger = logging.getLogger(__name__)


class LLMProvider(ABC):
    """
    Abstract interface for LLM-based text generation.

    Implement this to plug in OpenAI, Gemini, Ollama, etc.
    """

    @abstractmethod
    async def generate(self, prompt: str) -> str:
        """Generate text from a prompt.  Must handle retries internally."""
        ...


class TemplateNarrator:
    """
    Rule-based explanation generator — no LLM required.

    Produces structured natural-language summaries from engine scores,
    top features, and price zones.

    Example output::

        RELIANCE scores 82/100 (STRONG_BUY) for Position Trading.
        The Fundamental engine (score: 88) is the largest contributor,
        driven by improving ROE (+3.2% QoQ) and declining debt-to-equity
        (0.42 → 0.38).  The Technical engine (score: 76) confirms bullish
        momentum with RSI at 62.  Risk is moderate (score: 55) due to
        elevated India VIX.
        Entry zone: ₹2,840–₹2,870. Stop-loss: ₹2,760.
        Targets: ₹2,950 / ₹3,040 / ₹3,180.
    """

    SIGNAL_DESCRIPTORS = {
        "STRONG_BUY": "strong bullish opportunity",
        "BUY": "bullish setup",
        "HOLD": "neutral outlook — hold current position",
        "SELL": "bearish signal — consider reducing exposure",
        "STRONG_SELL": "strong bearish signal — consider exiting",
    }

    def generate_explanation(
        self,
        company_symbol: str,
        composite_score: float,
        recommendation: str,
        engine_scores: dict[str, dict],
        top_features: list[tuple] | None = None,
        zones: dict | None = None,
        trading_mode: str = "Position",
    ) -> str:
        """
        Generate a natural-language explanation.

        Parameters
        ----------
        company_symbol : str
            Stock ticker (e.g., "RELIANCE").
        composite_score : float
            Fused score (0-100).
        recommendation : str
            STRONG_BUY / BUY / HOLD / SELL / STRONG_SELL.
        engine_scores : dict
            {engine_name: {"score": float, "confidence": float, ...}}.
        top_features : list of (name, value, contribution), optional
            Top contributing features.
        zones : dict, optional
            Price zones from ZoneCalculator.
        trading_mode : str
            "Swing" / "Position" / "Long-Term".
        """
        parts: list[str] = []

        # Opening line
        descriptor = self.SIGNAL_DESCRIPTORS.get(recommendation, "")
        parts.append(
            f"{company_symbol} scores {composite_score:.0f}/100 "
            f"({recommendation.replace('_', ' ')}) for {trading_mode} Trading"
            f"{f' — {descriptor}' if descriptor else ''}."
        )

        # Engine breakdown — sort by score descending
        if engine_scores:
            sorted_engines = sorted(
                engine_scores.items(),
                key=lambda x: x[1].get("score", 50) if isinstance(x[1], dict) else 50,
                reverse=True,
            )

            # Top engine
            top_name, top_data = sorted_engines[0]
            top_score = top_data.get("score", 50) if isinstance(top_data, dict) else 50
            parts.append(
                f"The {top_name} engine (score: {top_score:.0f}) "
                f"is the largest contributor."
            )

            # Supporting engines
            for name, data in sorted_engines[1:3]:
                s = data.get("score", 50) if isinstance(data, dict) else 50
                if s >= 65:
                    parts.append(f"The {name} engine (score: {s:.0f}) supports the bullish case.")
                elif s <= 35:
                    parts.append(f"The {name} engine (score: {s:.0f}) flags a concern.")

            # Risk note
            risk_data = engine_scores.get("RISK")
            if isinstance(risk_data, dict):
                risk_score = risk_data.get("score", 50)
                if risk_score <= 35:
                    parts.append(f"⚠ Risk engine flags elevated risk (score: {risk_score:.0f}).")
                elif risk_score >= 65:
                    parts.append(f"Risk appears contained (score: {risk_score:.0f}).")

        # Top features
        if top_features:
            feature_strs = [
                f"{name} ({value:+.2f})" if isinstance(value, (int, float))
                else f"{name}"
                for name, value, _ in top_features[:3]
            ]
            parts.append(f"Key drivers: {', '.join(feature_strs)}.")

        # Price zones
        if zones:
            entry_low = zones.get("entry_price_low", 0)
            entry_high = zones.get("entry_price_high", 0)
            sl = zones.get("stop_loss", 0)
            targets = zones.get("targets", [])
            parts.append(
                f"Entry zone: ₹{entry_low:,.0f}–₹{entry_high:,.0f}. "
                f"Stop-loss: ₹{sl:,.0f}."
            )
            if targets:
                target_str = " / ".join(f"₹{t:,.0f}" for t in targets)
                parts.append(f"Targets: {target_str}.")

        return " ".join(parts)
