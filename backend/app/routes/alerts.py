"""Protected ingestion trigger and test alert routes."""

from __future__ import annotations

import secrets
from typing import Any

from fastapi import APIRouter, Depends, Header, HTTPException, Query, status
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.alerts import dispatch_alert
from app.config import get_settings
from app.db import get_db
from app.ingestion import run_ingestion
from app.models import AlertEvent
from app.schemas import AlertEventResponse, AlertTestRequest

router = APIRouter(prefix="/api", tags=["operations"])


def require_admin_key(x_api_key: str | None = Header(default=None)) -> None:
    """Protect write/trigger routes with ADMIN_INGEST_KEY when configured.

    In local development (ADMIN_INGEST_KEY unset), allow localhost testing.
    In production, require a matching X-API-Key header.
    """
    settings = get_settings()
    expected = (settings.admin_ingest_key or "").strip()
    if not expected:
        if settings.environment == "production":
            raise HTTPException(
                status_code=status.HTTP_403_FORBIDDEN,
                detail="ADMIN_INGEST_KEY must be set in production for trigger endpoints.",
            )
        return
    if not x_api_key or not secrets.compare_digest(x_api_key, expected):
        raise HTTPException(
            status_code=status.HTTP_401_UNAUTHORIZED,
            detail="Invalid or missing X-API-Key header.",
        )


@router.post("/ingest/run", dependencies=[Depends(require_admin_key)])
def trigger_ingestion(
    simulate: str | None = Query(default=None, pattern="^(NORMAL|HEAVY|VERY_HEAVY|EXTREME)$"),
    notify: bool = Query(default=False),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    run = run_ingestion(db, simulate_preset=simulate, notify_on_high=notify)
    return {
        "run_id": run.id,
        "status": run.status,
        "source": run.source,
        "is_simulated": run.is_simulated,
        "observation_date": run.observation_date,
        "zones_updated": run.zones_updated,
        "zones_expected": run.zones_expected,
        "fallback_used": run.fallback_used,
        "error_message": run.error_message,
        "duration_ms": run.duration_ms,
    }


@router.get("/alerts/recent", response_model=list[AlertEventResponse])
def recent_alerts(
    limit: int = Query(default=10, ge=1, le=50),
    db: Session = Depends(get_db),
) -> list[AlertEventResponse]:
    events = list(
        db.execute(select(AlertEvent).order_by(AlertEvent.created_at.desc()).limit(limit))
        .scalars()
        .all()
    )
    return [
        AlertEventResponse(
            id=e.id,
            created_at=e.created_at,
            kind=e.kind,
            channel=e.channel,
            status=e.status,
            title=e.title,
            message=e.message,
            affected_zones=e.affected_zones,
            is_test=e.is_test,
            response_code=e.response_code,
            error_message=e.error_message,
        )
        for e in events
    ]


@router.post(
    "/alerts/test",
    response_model=AlertEventResponse,
    dependencies=[Depends(require_admin_key)],
)
def send_test_alert(
    payload: AlertTestRequest,
    db: Session = Depends(get_db),
) -> AlertEventResponse:
    msg = payload.message or (
        "This is a TEST alert from the Arunachal Pradesh Early Landslide Warning "
        "research prototype. It is NOT an official warning."
    )
    event = dispatch_alert(
        db,
        kind="manual_test",
        title=payload.title or "Test Alert - Arunachal Landslide Prototype",
        message=msg,
        affected_zones=0,
        is_test=True,
    )
    return AlertEventResponse(
        id=event.id,
        created_at=event.created_at,
        kind=event.kind,
        channel=event.channel,
        status=event.status,
        title=event.title,
        message=event.message,
        affected_zones=event.affected_zones,
        is_test=event.is_test,
        response_code=event.response_code,
        error_message=event.error_message,
    )
