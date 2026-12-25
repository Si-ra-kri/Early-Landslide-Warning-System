"""Health and readiness endpoints for uptime monitors and deployment checks."""

from __future__ import annotations

from datetime import datetime, timezone

from fastapi import APIRouter, Depends, Response, status
from sqlalchemy import func, select, text
from sqlalchemy.orm import Session

from app import __version__
from app.config import get_settings
from app.db import get_db
from app.models import IngestionRun, Zone
from app.schemas import HealthResponse
from app.scoring import get_season_status

router = APIRouter(tags=["health"])


def _is_stale(last_good_at: datetime | None, stale_after_hours: int) -> bool:
    if last_good_at is None:
        return True
    ts = last_good_at if last_good_at.tzinfo else last_good_at.replace(tzinfo=timezone.utc)
    age_h = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0
    return age_h > stale_after_hours


@router.get("/api/health", response_model=HealthResponse)
def health(response: Response, db: Session = Depends(get_db)) -> HealthResponse:
    settings = get_settings()
    db_status = "ok"
    zones_count = 0
    last_good = None
    last_run = None
    dialect = "unknown"

    try:
        db.execute(text("SELECT 1"))
        dialect = db.get_bind().dialect.name
        zones_count = int(db.execute(select(func.count(Zone.zone_id))).scalar_one())
        last_good = db.execute(
            select(IngestionRun)
            .where(IngestionRun.status.in_(["success", "partial"]))
            .order_by(IngestionRun.started_at.desc())
            .limit(1)
        ).scalar_one_or_none()
        last_run = db.execute(
            select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)
        ).scalar_one_or_none()
    except Exception:
        db_status = "error"
        response.status_code = status.HTTP_503_SERVICE_UNAVAILABLE

    last_good_at = last_good.finished_at if last_good else None
    return HealthResponse(
        status="ok" if db_status == "ok" else "degraded",
        service=settings.app_name,
        version=__version__,
        database=db_status,
        db_dialect=dialect,
        zones_count=zones_count,
        last_good_run_at=last_good_at,
        last_run_status=last_run.status if last_run else None,
        stale=_is_stale(last_good_at, settings.stale_after_hours),
        season_status=get_season_status(),
    )
