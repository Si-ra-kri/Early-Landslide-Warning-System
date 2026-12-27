"""Metadata, latest status, run ledger, science artifacts, and scenario endpoints."""

from __future__ import annotations

import json
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from fastapi import APIRouter, Depends, Query
from sqlalchemy import select
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import get_db
from app.models import IngestionRun, Zone, ZoneLatestStatus
from app.schemas import LatestStatusResponse, RunSummary
from app.scoring import (
    PRIORITY_MATRIX,
    PRIORITY_ORDER,
    RAIN_PRESETS,
    SEVERITY_BANDS,
    SEVERITY_ORDER,
    get_season_status,
    score_zone_rainfall,
    value_at_percentile,
)

router = APIRouter(prefix="/api", tags=["status"])


def _load_json_if_exists(path_str: str) -> dict[str, Any] | None:
    p = Path(path_str)
    if not p.exists():
        return None
    try:
        return json.loads(p.read_text(encoding="utf-8"))
    except Exception:
        return None


@router.get("/meta")
def get_meta() -> dict[str, Any]:
    """Static methodology metadata, honesty notice, and optional science audit summaries."""
    settings = get_settings()
    base = _load_json_if_exists(settings.seed_meta_path) or {}
    return {
        "severity_bands": base.get("severity_bands", SEVERITY_BANDS),
        "severity_order": base.get("severity_order", SEVERITY_ORDER),
        "priority_matrix": base.get(
            "priority_matrix",
            {f"{s} x {c}": p for (s, c), p in PRIORITY_MATRIX.items()},
        ),
        "priority_order": base.get("priority_order", PRIORITY_ORDER),
        "presets": base.get("presets", RAIN_PRESETS),
        "rain_years": base.get("rain_years", [2018, 2019, 2020, 2021, 2022]),
        "n_days": base.get("n_days", 610),
        "disclaimer": (
            "Research prototype - NOT an official landslide warning service. "
            "Rainfall levels measure position within each zone's 2018–2022 June–September "
            "NASA IMERG distribution and are NOT calibrated landslide probabilities."
        ),
        "source_mismatch_note": (
            "Historical baselines use NASA GPM IMERG-Daily (satellite, Jun–Sep 2018–2022). "
            "Daily live/recent rainfall uses Open-Meteo (NWP/ERA5-backed, CC BY 4.0)."
        ),
        "season_status": get_season_status(),
        "ml_metrics": _load_json_if_exists(settings.ml_metrics_path),
        "bias_report": _load_json_if_exists(settings.bias_report_path),
        "dated_events_audit": _load_json_if_exists(settings.dated_audit_path),
    }


@router.get("/status/latest", response_model=LatestStatusResponse)
def get_latest_status(db: Session = Depends(get_db)) -> LatestStatusResponse:
    settings = get_settings()
    last_good = db.execute(
        select(IngestionRun)
        .where(IngestionRun.status.in_(["success", "partial"]))
        .order_by(IngestionRun.started_at.desc())
        .limit(1)
    ).scalar_one_or_none()
    last_attempt = db.execute(
        select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(1)
    ).scalar_one_or_none()

    rows = list(db.execute(select(ZoneLatestStatus)).scalars().all())
    prio_counts = {k: 0 for k in PRIORITY_ORDER}
    sev_counts = {k: 0 for k in SEVERITY_ORDER}
    zones_map: dict[str, dict[str, Any]] = {}

    for r in rows:
        prio_counts[r.priority] = prio_counts.get(r.priority, 0) + 1
        sev_counts[r.rainfall_severity] = sev_counts.get(r.rainfall_severity, 0) + 1
        zones_map[r.zone_id] = {
            "observation_date": r.observation_date,
            "source": r.source,
            "is_simulated": r.is_simulated,
            "r24_mm": r.r24_mm,
            "r72_mm": r.r72_mm,
            "r24_forecast_mm": r.r24_forecast_mm,
            "pctl_r24": r.pctl_r24,
            "pctl_r72": r.pctl_r72,
            "pctl_effective": r.pctl_effective,
            "rainfall_severity": r.rainfall_severity,
            "susc_source": r.susc_source,
            "susc_class": r.susc_class,
            "priority": r.priority,
            "season_status": r.season_status,
        }

    last_good_at = last_good.finished_at if last_good else None
    stale = True
    if last_good_at is not None:
        ts = last_good_at if last_good_at.tzinfo else last_good_at.replace(tzinfo=timezone.utc)
        stale = (datetime.now(timezone.utc) - ts).total_seconds() / 3600.0 > settings.stale_after_hours

    affected = prio_counts["WATCH"] + prio_counts["WARNING"] + prio_counts["HIGH"]
    obs_date = last_good.observation_date if last_good else None
    season = get_season_status(obs_date) if obs_date else get_season_status()
    fallback_used = bool(last_attempt and last_attempt.status == "failed" and last_good is not None)

    return LatestStatusResponse(
        has_live_data=bool(rows),
        source=last_good.source if last_good else None,
        is_simulated=bool(last_good.is_simulated) if last_good else False,
        observation_date=obs_date,
        last_good_run_at=last_good_at,
        last_attempt_at=last_attempt.finished_at if last_attempt else None,
        last_attempt_status=last_attempt.status if last_attempt else None,
        fallback_used=fallback_used,
        stale=stale,
        season_status=season,
        priority_counts=prio_counts,
        severity_counts=sev_counts,
        affected_zones=affected,
        source_note=(
            "Daily precipitation from Open-Meteo (NWP/ERA5-backed) compared against "
            "each zone's 2018–2022 Jun–Sep NASA IMERG distribution."
            if rows and not (last_good and last_good.is_simulated)
            else (
                "SIMULATED scenario data - NOT real rainfall observations."
                if last_good and last_good.is_simulated
                else "No daily ingestion run has completed yet. Use Scenario mode to explore."
            )
        ),
        bias_summary=_load_json_if_exists(settings.bias_report_path),
        zones=zones_map,
    )


@router.get("/runs", response_model=list[RunSummary])
def list_runs(
    limit: int = Query(default=15, ge=1, le=100),
    db: Session = Depends(get_db),
) -> list[RunSummary]:
    runs = list(
        db.execute(select(IngestionRun).order_by(IngestionRun.started_at.desc()).limit(limit))
        .scalars()
        .all()
    )
    return [
        RunSummary(
            id=r.id,
            started_at=r.started_at,
            finished_at=r.finished_at,
            status=r.status,
            source=r.source,
            is_simulated=r.is_simulated,
            observation_date=r.observation_date,
            zones_expected=r.zones_expected,
            zones_updated=r.zones_updated,
            fallback_used=r.fallback_used,
            error_message=r.error_message,
            duration_ms=r.duration_ms,
        )
        for r in runs
    ]


@router.get("/scenario")
def score_scenario(
    preset: str | None = Query(default=None, description="NORMAL, HEAVY, VERY_HEAVY, or EXTREME"),
    r24_mm: float | None = Query(default=None, ge=0.0, le=1000.0),
    r72_mm: float | None = Query(default=None, ge=0.0, le=2000.0),
    susc_mode: str = Query(default="active", pattern="^(active|baseline)$"),
    db: Session = Depends(get_db),
) -> dict[str, Any]:
    """Server-side scenario classification (mirrors client math for auditability)."""
    zones = list(db.execute(select(Zone).order_by(Zone.zone_id)).scalars().all())
    prio_counts = {k: 0 for k in PRIORITY_ORDER}
    results: dict[str, dict[str, Any]] = {}

    preset_key = preset.upper() if preset else None
    q = RAIN_PRESETS.get(preset_key) if preset_key else None

    for z in zones:
        if q is not None:
            zr24 = value_at_percentile(z.cdf_pts, z.r24_cdf, q * 100.0)
            zr72 = value_at_percentile(z.cdf_pts, z.r72_cdf, q * 100.0)
        else:
            zr24 = r24_mm if r24_mm is not None else 0.0
            zr72 = r72_mm if r72_mm is not None else 0.0
        susc_class = (
            z.baseline_susc_class
            if susc_mode == "baseline"
            else (z.ml_susc_class or z.baseline_susc_class)
        )
        scored = score_zone_rainfall(zr24, zr72, z.cdf_pts, z.r24_cdf, z.r72_cdf, susc_class)
        prio_counts[scored["priority"]] += 1
        results[z.zone_id] = scored

    return {
        "is_simulated": True,
        "label": f"SCENARIO SIMULATION ({preset_key})" if preset_key else "CUSTOM SCENARIO SIMULATION",
        "susc_mode": susc_mode,
        "priority_counts": prio_counts,
        "affected_zones": prio_counts["WATCH"] + prio_counts["WARNING"] + prio_counts["HIGH"],
        "zones": results,
    }
