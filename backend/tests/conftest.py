"""Shared pytest fixtures using an isolated temporary SQLite database."""

from __future__ import annotations

import os
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

BACKEND_DIR = Path(__file__).resolve().parents[1]
if str(BACKEND_DIR) not in sys.path:
    sys.path.insert(0, str(BACKEND_DIR))


@pytest.fixture()
def client(tmp_path: Path):
    db_file = tmp_path / "test_landslides.db"
    db_url = f"sqlite:///{db_file.as_posix()}"
    os.environ["DATABASE_URL"] = db_url
    os.environ["ENVIRONMENT"] = "development"
    os.environ.pop("ADMIN_INGEST_KEY", None)

    from app import config, db
    from app.main import app
    from app.seed import seed_database

    config.get_settings.cache_clear()
    eng = db.configure_engine(db_url)
    db.init_db(eng)
    with db.SessionLocal() as session:
        seed_database(session)

    with TestClient(app) as tc:
        yield tc

    eng.dispose()
    config.get_settings.cache_clear()
