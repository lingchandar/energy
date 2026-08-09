"""
QuantAlpha AI — News & Sentiment Models
========================================
Articles, exchange filings, economic events, and LLM-generated
sentiment analysis results.

Design rationale
----------------
* **NewsArticle ↔ Company** is many-to-many via ``NewsCompanyLink``,
  because a single article may mention multiple stocks.
* **NewsSentiment** stores per-model, per-company sentiment so we can
  A/B test models and track drift.  ``company_id = NULL`` means the
  sentiment is for the article overall (not company-specific).
* **content_hash** (SHA-256) on NewsArticle prevents duplicate ingestion
  from multiple news-feed sources.
* **ExchangeFiling** is separate from NewsArticle because filings have
  structured metadata (filing_type, source_exchange) and are
  authoritative — they feed the Fundamental engine directly.
* **EconomicEvent** powers the Macro AI engine by storing scheduled
  macro releases with actual-vs-forecast deltas.
"""

from __future__ import annotations

from datetime import date, datetime
from typing import TYPE_CHECKING, Optional

from sqlalchemy import (
    BigInteger,
    Boolean,
    Date,
    DateTime,
    Enum,
    ForeignKey,
    Index,
    Integer,
    Numeric,
    String,
    Text,
    UniqueConstraint,
)
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.models.base import Base, TimestampMixin
from app.models.enums import EconomicImpact, SentimentLabel

if TYPE_CHECKING:
    from app.models.company import Company


# ═══════════════════════════════════════════════════════════════════════════
# News Article
# ═══════════════════════════════════════════════════════════════════════════


class NewsArticle(TimestampMixin, Base):
    """
    News article with an LLM-generated summary.

    Indexes
    -------
    * ``content_hash`` UNIQUE — SHA-256 de-duplication across scrapers.
    * ``published_at DESC`` — the Sentiment engine always reads newest
      articles first.
    * ``source`` — for filtering by feed provider.

    Note: A GIN index on ``title`` for full-text search should be added
    via an Alembic migration as a functional index:
        CREATE INDEX ix_news_title_fts ON news_articles
        USING gin(to_tsvector('english', title));
    """

    __tablename__ = "news_articles"
    __table_args__ = (
        UniqueConstraint("content_hash", name="uq_news_articles_content_hash"),
        Index("ix_news_articles_published_at", "published_at", postgresql_ops={"published_at": "DESC"}),
        Index("ix_news_articles_source", "source"),
        Index("ix_news_articles_category", "category"),
        {
            "comment": (
                "News articles with LLM-generated summaries. "
                "Add GIN full-text index on title via migration."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    title: Mapped[str] = mapped_column(String(500), nullable=False)
    source: Mapped[Optional[str]] = mapped_column(String(100), nullable=True)
    source_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    published_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
    )
    content_hash: Mapped[Optional[str]] = mapped_column(String(64), nullable=True)
    raw_content: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    llm_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    language: Mapped[str] = mapped_column(String(10), server_default="en", default="en")

    # --- Relationships ---
    company_links: Mapped[list[NewsCompanyLink]] = relationship(
        "NewsCompanyLink", back_populates="article", lazy="selectin",
    )
    sentiments: Mapped[list[NewsSentiment]] = relationship(
        "NewsSentiment", back_populates="article", lazy="selectin",
    )


# ═══════════════════════════════════════════════════════════════════════════
# News ↔ Company Link (many-to-many)
# ═══════════════════════════════════════════════════════════════════════════


class NewsCompanyLink(Base):
    """
    Many-to-many link between a news article and mentioned companies.

    ``relevance_score`` (0.00–1.00) indicates how central the company is
    to the article.  ``is_primary = True`` marks the article's main subject.
    """

    __tablename__ = "news_company_links"
    __table_args__ = (
        UniqueConstraint(
            "article_id", "company_id",
            name="uq_news_company_links_article_company",
        ),
        Index("ix_news_company_links_company", "company_id"),
        {"comment": "Links news articles to mentioned companies (M:N)"},
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("news_articles.id"), nullable=False,
    )
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    relevance_score: Mapped[Optional[float]] = mapped_column(
        Numeric(3, 2), nullable=True,
    )
    is_primary: Mapped[bool] = mapped_column(Boolean, default=False, server_default="false")

    # --- Relationships ---
    article: Mapped[NewsArticle] = relationship("NewsArticle", back_populates="company_links")
    company: Mapped[Company] = relationship("Company", back_populates="news_links")


# ═══════════════════════════════════════════════════════════════════════════
# News Sentiment
# ═══════════════════════════════════════════════════════════════════════════


class NewsSentiment(Base):
    """
    Sentiment analysis result for an article, optionally per-company.

    Storing ``model_name`` and ``model_version`` enables us to re-score
    articles when we upgrade the sentiment model and track score drift.

    Indexes
    -------
    * (article_id, company_id, model_version) UNIQUE — one score per
      model version per article-company pair.
    * (company_id, analyzed_at DESC) — the Sentiment engine queries
      "latest sentiment for stock X".
    """

    __tablename__ = "news_sentiments"
    __table_args__ = (
        UniqueConstraint(
            "article_id", "company_id", "model_version",
            name="uq_news_sentiments_article_company_model",
        ),
        Index(
            "ix_news_sentiments_company_analyzed",
            "company_id", "analyzed_at",
            postgresql_ops={"analyzed_at": "DESC"},
        ),
        {
            "comment": (
                "Sentiment analysis per article, optionally per company. "
                "Supports multi-model versioning."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    article_id: Mapped[int] = mapped_column(
        BigInteger, ForeignKey("news_articles.id"), nullable=False,
    )
    company_id: Mapped[Optional[str]] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=True,
    )
    sentiment_score: Mapped[float] = mapped_column(
        Numeric(4, 3), nullable=False,  # -1.000 to +1.000
    )
    sentiment_label: Mapped[SentimentLabel] = mapped_column(
        Enum(SentimentLabel, name="sentiment_label_enum", create_constraint=False),
        nullable=False,
    )
    confidence: Mapped[Optional[float]] = mapped_column(Numeric(4, 3), nullable=True)
    model_name: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    model_version: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    analyzed_at: Mapped[Optional[datetime]] = mapped_column(
        DateTime(timezone=True), nullable=True,
    )

    # --- Relationships ---
    article: Mapped[NewsArticle] = relationship("NewsArticle", back_populates="sentiments")


# ═══════════════════════════════════════════════════════════════════════════
# Exchange Filing
# ═══════════════════════════════════════════════════════════════════════════


class ExchangeFiling(TimestampMixin, Base):
    """
    Exchange filings: board meeting outcomes, insider trading disclosures,
    AGM/EGM notices, SEBI submissions, etc.

    These are authoritative company communications — distinct from
    news articles.  The ``llm_summary`` and ``sentiment_score`` are
    computed by the same pipeline that processes news.

    Indexes
    -------
    * (company_id, filing_date DESC) — "latest filings for stock X".
    * filing_type — filter by category (Board Meeting, Insider, etc.).
    * filing_date — cross-company filing calendar view.
    """

    __tablename__ = "exchange_filings"
    __table_args__ = (
        Index(
            "ix_exch_filings_company_date",
            "company_id", "filing_date",
            postgresql_ops={"filing_date": "DESC"},
        ),
        Index("ix_exch_filings_type", "filing_type"),
        Index("ix_exch_filings_date", "filing_date"),
        {
            "comment": (
                "Exchange filings: board meetings, insider trading, "
                "AGM notices, SEBI submissions."
            ),
        },
    )

    id: Mapped[int] = mapped_column(BigInteger, primary_key=True, autoincrement=True)
    company_id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True), ForeignKey("companies.id"), nullable=False,
    )
    filing_type: Mapped[str] = mapped_column(String(50), nullable=False)
    filing_date: Mapped[date] = mapped_column(Date, nullable=False)
    title: Mapped[Optional[str]] = mapped_column(String(500), nullable=True)
    description: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    document_url: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    source_exchange: Mapped[Optional[str]] = mapped_column(String(10), nullable=True)
    llm_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
    sentiment_score: Mapped[Optional[float]] = mapped_column(
        Numeric(4, 3), nullable=True,
    )

    # --- Relationships ---
    company: Mapped[Company] = relationship("Company", back_populates="exchange_filings")


# ═══════════════════════════════════════════════════════════════════════════
# Economic Event
# ═══════════════════════════════════════════════════════════════════════════


class EconomicEvent(TimestampMixin, Base):
    """
    Macro-economic event calendar (GDP, CPI, RBI policy, US Fed, etc.).

    The Macro AI engine uses ``actual_value − forecast_value`` (surprise
    delta) as a key signal.  ``impact_level`` tags events as LOW → CRITICAL
    so the engine can weight them differently.

    Indexes
    -------
    * (country, scheduled_at) — "upcoming Indian events".
    * (category, scheduled_at) — "all inflation readings globally".
    * impact_level — quick filter for high-impact events.
    """

    __tablename__ = "economic_events"
    __table_args__ = (
        Index("ix_econ_events_country_scheduled", "country", "scheduled_at"),
        Index("ix_econ_events_category_scheduled", "category", "scheduled_at"),
        Index("ix_econ_events_impact", "impact_level"),
        {
            "comment": (
                "Macro-economic events calendar with actual vs. forecast "
                "values. Powers the Macro AI engine."
            ),
        },
    )

    id: Mapped[int] = mapped_column(Integer, primary_key=True, autoincrement=True)
    event_name: Mapped[str] = mapped_column(String(200), nullable=False)
    country: Mapped[str] = mapped_column(String(3), nullable=False)
    category: Mapped[Optional[str]] = mapped_column(String(50), nullable=True)
    scheduled_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), nullable=False,
    )
    actual_value: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    forecast_value: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    previous_value: Mapped[Optional[float]] = mapped_column(Numeric(12, 4), nullable=True)
    impact_level: Mapped[Optional[EconomicImpact]] = mapped_column(
        Enum(EconomicImpact, name="economic_impact_enum", create_constraint=False),
        nullable=True,
    )
    unit: Mapped[Optional[str]] = mapped_column(String(20), nullable=True)
    llm_summary: Mapped[Optional[str]] = mapped_column(Text, nullable=True)
