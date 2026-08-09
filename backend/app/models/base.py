"""
QuantAlpha AI — SQLAlchemy Base & Mixins
========================================
Shared base class, timestamp mixin, and engine/session factory.
All models inherit from `Base`.
"""

from datetime import datetime, timezone
from uuid import uuid4

from sqlalchemy import MetaData, text
from sqlalchemy.dialects.postgresql import UUID as PG_UUID
from sqlalchemy.orm import (
    DeclarativeBase,
    Mapped,
    mapped_column,
)

# ---------------------------------------------------------------------------
# Naming convention — keeps auto-generated constraint names deterministic,
# which is critical for Alembic migrations on PostgreSQL.
# ---------------------------------------------------------------------------
NAMING_CONVENTION = {
    "ix": "ix_%(column_0_label)s",
    "uq": "uq_%(table_name)s_%(column_0_name)s",
    "ck": "ck_%(table_name)s_%(constraint_name)s",
    "fk": "fk_%(table_name)s_%(column_0_name)s_%(referred_table_name)s",
    "pk": "pk_%(table_name)s",
}


class Base(DeclarativeBase):
    """
    Declarative base for all QuantAlpha models.

    Features
    --------
    * Deterministic constraint naming via ``metadata.naming_convention``.
    * Default ``__repr__`` that shows PK + class name.
    """

    metadata = MetaData(naming_convention=NAMING_CONVENTION)

    def __repr__(self) -> str:
        pk_cols = [c.name for c in self.__table__.primary_key.columns]
        pk_vals = ", ".join(f"{c}={getattr(self, c, '?')}" for c in pk_cols)
        return f"<{self.__class__.__name__}({pk_vals})>"


# ---------------------------------------------------------------------------
# Reusable Mixins
# ---------------------------------------------------------------------------


class TimestampMixin:
    """Adds ``created_at`` and ``updated_at`` columns to any model."""

    created_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        nullable=False,
    )
    updated_at: Mapped[datetime] = mapped_column(
        default=lambda: datetime.now(timezone.utc),
        server_default=text("NOW()"),
        onupdate=lambda: datetime.now(timezone.utc),
        nullable=False,
    )


class UUIDPrimaryKeyMixin:
    """Generates a UUID v4 primary key column named ``id``."""

    id: Mapped[str] = mapped_column(
        PG_UUID(as_uuid=True),
        primary_key=True,
        default=uuid4,
        server_default=text("gen_random_uuid()"),
    )
