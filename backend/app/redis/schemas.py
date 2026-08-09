"""
QuantAlpha AI — Redis Key Schema & Helpers
===========================================
Centralised Redis key patterns for caching, sessions, and real-time data.
All keys follow the pattern: ``qa:{domain}:{identifier}`` for namespace
isolation across environments (use ``qa-staging:`` prefix in staging).

TTL Constants are in seconds.
"""

from __future__ import annotations


class TTL:
    """Standard TTL values (seconds) for each cache tier."""

    REALTIME_PRICE = 30          # Live market price during market hours
    INTRADAY_CACHE = 60          # Intraday candle data cache
    ENGINE_SCORES = 3600         # 1 hour — engine scores refresh cycle
    RECOMMENDATION = 3600        # 1 hour — recommendations cache
    RANKINGS = 21600             # 6 hours — top-ranked stock lists
    FUNDAMENTALS = 86400         # 24 hours — fundamental data rarely changes intraday
    SHAREHOLDING = 86400         # 24 hours — quarterly data
    SESSION = 86400              # 24 hours — user session
    RATE_LIMIT = 60              # 1 minute — API rate-limiting window
    MARKET_STATUS = 30           # 30 seconds — market open/close check
    NEWS_LATEST = 300            # 5 minutes — latest news per company
    NEWS_TRENDING = 600          # 10 minutes — trending news
    GLOBAL_PRICE = 60            # 1 minute — global instrument prices
    MACRO_DASHBOARD = 1800       # 30 minutes — macro dashboard aggregate


class RedisKeys:
    """
    Centralised Redis key builder.

    Usage::

        from app.redis.schemas import RedisKeys, TTL

        key = RedisKeys.latest_price("RELIANCE")
        await redis.setex(key, TTL.REALTIME_PRICE, json.dumps(data))

        key = RedisKeys.engine_scores(company_id, "SWING")
        cached = await redis.get(key)
    """

    PREFIX = "qa"

    # ── Sessions ──────────────────────────────────────────────────────

    @staticmethod
    def session(session_id: str) -> str:
        """User session data (JWT claims, CSRF token)."""
        return f"qa:session:{session_id}"

    # ── Market Data ───────────────────────────────────────────────────

    @staticmethod
    def latest_price(symbol: str) -> str:
        """Latest CMP for a stock (refreshed every 30s during market hours)."""
        return f"qa:price:latest:{symbol}"

    @staticmethod
    def market_status() -> str:
        """Market open/close/pre-open status flag."""
        return "qa:market:status"

    # ── Engine Scores ─────────────────────────────────────────────────

    @staticmethod
    def engine_scores(company_id: str, trading_mode: str) -> str:
        """All 9 engine scores for a company under a specific trading mode."""
        return f"qa:scores:{company_id}:{trading_mode}"

    @staticmethod
    def engine_score_single(company_id: str, engine_type: str) -> str:
        """Single engine score (used for score-change alerts)."""
        return f"qa:score:{company_id}:{engine_type}"

    # ── Recommendations ───────────────────────────────────────────────

    @staticmethod
    def recommendation(company_id: str, trading_mode: str) -> str:
        """Latest fused recommendation for a company + mode."""
        return f"qa:rec:{company_id}:{trading_mode}"

    # ── Rankings ──────────────────────────────────────────────────────

    @staticmethod
    def rankings(trading_mode: str, date: str) -> str:
        """Date-specific ranked list (sorted set of company_id:score)."""
        return f"qa:rankings:{trading_mode}:{date}"

    @staticmethod
    def top_picks(trading_mode: str) -> str:
        """Current top-N picks for a trading mode (dashboard widget)."""
        return f"qa:top_picks:{trading_mode}"

    # ── Fundamentals Cache ────────────────────────────────────────────

    @staticmethod
    def fundamentals(company_id: str) -> str:
        """Cached fundamental snapshot (latest IS + BS + CF)."""
        return f"qa:fundamentals:{company_id}"

    @staticmethod
    def shareholding(company_id: str) -> str:
        """Cached latest shareholding pattern."""
        return f"qa:shareholding:{company_id}"

    # ── Rate Limiting ─────────────────────────────────────────────────

    @staticmethod
    def rate_limit(user_id: str, endpoint: str) -> str:
        """Sliding-window rate limiter counter."""
        return f"qa:ratelimit:{user_id}:{endpoint}"

    # ── User Cache ────────────────────────────────────────────────────

    @staticmethod
    def user_watchlists(user_id: str) -> str:
        """Cached user watchlist summaries."""
        return f"qa:user:watchlists:{user_id}"

    @staticmethod
    def user_alerts(user_id: str) -> str:
        """Cached active alerts for a user."""
        return f"qa:user:alerts:{user_id}"

    # ── News Cache ────────────────────────────────────────────────────

    @staticmethod
    def latest_news(company_id: str) -> str:
        """Latest news articles for a company."""
        return f"qa:news:latest:{company_id}"

    @staticmethod
    def trending_news() -> str:
        """Currently trending news articles (cross-company)."""
        return "qa:news:trending"

    # ── Global Market Data ────────────────────────────────────────────

    @staticmethod
    def global_instrument_price(symbol: str) -> str:
        """Latest price for a global instrument (index, commodity, etc.)."""
        return f"qa:global:price:{symbol}"

    @staticmethod
    def macro_dashboard() -> str:
        """Pre-computed macro dashboard aggregate data."""
        return "qa:macro:dashboard"

    # ── Decision Tracking ─────────────────────────────────────────────

    @staticmethod
    def active_decisions_count() -> str:
        """Count of currently active decision logs (dashboard stat)."""
        return "qa:decisions:active_count"

    @staticmethod
    def accuracy_stats(trading_mode: str) -> str:
        """Cached accuracy statistics per trading mode."""
        return f"qa:decisions:accuracy:{trading_mode}"
