"""Database engine, session factory, and idempotent schema initialization."""

from __future__ import annotations

import logging
from collections.abc import Generator
from pathlib import Path

from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Session, sessionmaker

from app.config import get_settings

logger = logging.getLogger(__name__)


class Base(DeclarativeBase):
    pass


def _build_engine(database_url: str) -> Engine:
    if database_url.startswith("sqlite"):
        return create_engine(
            database_url,
            connect_args={"check_same_thread": False},
            future=True,
        )
    # Postgres / Neon serverless tuning: recycle stale connections on scale-to-zero
    return create_engine(
        database_url,
        pool_pre_ping=True,
        pool_size=5,
        max_overflow=5,
        pool_recycle=300,
        future=True,
    )


_settings = get_settings()
engine: Engine = _build_engine(_settings.database_url)
SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)


def configure_engine(database_url: str) -> Engine:
    """Reconfigure global engine (used by pytest fixtures)."""
    global engine, SessionLocal
    engine = _build_engine(database_url)
    SessionLocal = sessionmaker(bind=engine, autocommit=False, autoflush=False, class_=Session)
    return engine


def get_db() -> Generator[Session, None, None]:
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


def is_postgres_engine(eng: Engine | None = None) -> bool:
    target = eng or engine
    return target.dialect.name == "postgresql"


def init_db(eng: Engine | None = None) -> None:
    """Create schema idempotently (PostGIS on Postgres, ORM tables on SQLite)."""
    target = eng or engine
    # Import models so metadata is populated before create_all
    from app import models  # noqa: F401

    if is_postgres_engine(target):
        sql_path = Path(__file__).resolve().parents[1] / "sql" / "001_init.sql"
        sql_text = sql_path.read_text(encoding="utf-8")
        with target.begin() as conn:
            for statement in sql_text.split(";"):
                stmt = statement.strip()
                if stmt:
                    conn.execute(text(stmt))
        logger.info("PostgreSQL/PostGIS schema verified from %s", sql_path.name)
    else:
        Base.metadata.create_all(bind=target)
        logger.info("SQLite schema verified (%s)", target.url)
