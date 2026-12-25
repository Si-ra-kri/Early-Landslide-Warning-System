"""Daily rainfall ingestion from Open-Meteo with retries and last-good fallback.

Design notes:
- Historical CDF baselines come from NASA GPM IMERG-Daily (2018-2022 Jun-Sep, 0.1 deg).
- Daily live/recent rainfall comes from Open-Meteo (free, no key, CC BY 4.0, non-commercial).
- We group zone centroids to 0.1 deg cells before querying Open-Meteo (~11 km, matching
  both IMERG and global NWP resolution) to cut HTTP calls from ~15 to ~8 per daily run.
- On API failure or incomplete coverage (<95% of zones), we keep the previous
  `zone_latest_status` intact and log `status='failed'` with `fallback_used=True`.
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timezone
from typing import Any

import httpx
from sqlalchemy import select
from sqlalchemy.orm import Session, defer

from app.alerts import dispatch_alert
from app.config import get_settings
from app.db import is_postgres_engine
from app.models import IngestionRun, RainfallHistory, Zone, ZoneLatestStatus
from app.scoring import (
    RAIN_PRESETS,
    get_season_status,
    score_zone_rainfall,
    value_at_percentile,
)

logger = logging.getLogger(__name__)

MIN_COVERAGE_RATIO = 0.95
SOURCE_OPEN_METEO = "open_meteo_daily"


def _fetch_batch_with_retry(
    client: httpx.Client,
    url: str,
    lats: list[float],
    lons: list[float],
    max_retries: int,
    backoff_s: float,
) -> list[dict[str, Any]]:
    params = {
        "latitude": ",".join(f"{lat:.3f}" for lat in lats),
        "longitude": ",".join(f"{lon:.3f}" for lon in lons),
        "daily": "precipitation_sum",
        "past_days": 3,
        "forecast_days": 2,
        "timezone": "Asia/Kolkata",
    }
    last_err: Exception | None = None
    for attempt in range(1, max_retries + 1):
        try:
            resp = client.get(url, params=params)
            if resp.status_code in (429, 500, 502, 503, 504):
                raise httpx.HTTPStatusError(
                    f"Transient HTTP {resp.status_code}",
                    request=resp.request,
                    response=resp,
                )
            resp.raise_for_status()
            data = resp.json()
            return data if isinstance(data, list) else [data]
        except Exception as exc:
            last_err = exc
            if attempt < max_retries:
                sleep_for = backoff_s * (2 ** (attempt - 1))
                logger.warning(
                    "Open-Meteo batch attempt %d/%d failed (%s); retrying in %.1fs",
                    attempt,
                    max_retries,
                    exc,
                    sleep_for,
                )
                time.sleep(sleep_for)
    assert last_err is not None
    raise last_err


def _extract_rainfall(loc_payload: dict[str, Any]) -> dict[str, Any] | None:
    """Parse Open-Meteo daily payload into yesterday R24, 3-day R72, and today forecast."""
    daily = loc_payload.get("daily") or {}
    dates = daily.get("time") or []
    precip = daily.get("precipitation_sum") or []
    if len(dates) < 3 or len(precip) != len(dates):
        return None

    # Open-Meteo with past_days=3, forecast_days=2 returns:
    # [d-3, d-2, d-1 (yesterday), d0 (today), d+1 (tomorrow)]
    if len(dates) >= 4:
        obs_idx = len(dates) - 3  # yesterday (last completed day)
        fc_idx = len(dates) - 2   # today forecast
    else:
        obs_idx = len(dates) - 1
        fc_idx = None

    window_start = max(0, obs_idx - 2)
    window_vals = precip[window_start : obs_idx + 1]
    if any(v is None for v in window_vals):
        return None

    r24 = max(0.0, float(precip[obs_idx]))
    r72 = max(0.0, sum(float(v) for v in window_vals))
    fc = None
    if fc_idx is not None and precip[fc_idx] is not None:
        fc = max(0.0, float(precip[fc_idx]))

    return {
        "observation_date": str(dates[obs_idx]),
        "r24_mm": r24,
        "r72_mm": r72,
        "r24_forecast_mm": fc,
    }


def fetch_open_meteo_for_zones(zones: list[Zone]) -> tuple[dict[str, dict[str, Any]], dict[str, Any]]:
    """Fetch Open-Meteo daily precipitation grouped on a 0.1 deg grid."""
    settings = get_settings()
    # Map rounded 0.1-deg cell -> list of zone_ids
    cell_to_zones: dict[tuple[float, float], list[str]] = {}
    for z in zones:
        key = (round(z.centroid_lat, 1), round(z.centroid_lon, 1))
        cell_to_zones.setdefault(key, []).append(z.zone_id)

    grid_keys = sorted(cell_to_zones.keys())
    batch_size = max(1, settings.open_meteo_batch_size)
    results: dict[str, dict[str, Any]] = {}
    batches = 0

    with httpx.Client(timeout=settings.open_meteo_timeout_s) as client:
        for i in range(0, len(grid_keys), batch_size):
            chunk = grid_keys[i : i + batch_size]
            lats = [k[0] for k in chunk]
            lons = [k[1] for k in chunk]
            payloads = _fetch_batch_with_retry(
                client,
                url=settings.open_meteo_url,
                lats=lats,
                lons=lons,
                max_retries=settings.open_meteo_max_retries,
                backoff_s=settings.open_meteo_backoff_s,
            )
            batches += 1
            if len(payloads) != len(chunk):
                raise ValueError(
                    f"Open-Meteo returned {len(payloads)} entries for {len(chunk)} coordinates"
                )
            for key, payload in zip(chunk, payloads):
                parsed = _extract_rainfall(payload)
                if parsed is None:
                    continue
                for zid in cell_to_zones[key]:
                    results[zid] = parsed

    meta = {
        "unique_grid_points": len(grid_keys),
        "http_batches": batches,
        "provider": "Open-Meteo (CC BY 4.0, non-commercial)",
        "url": settings.open_meteo_url,
    }
    return results, meta


def _upsert_scores(
    session: Session,
    run: IngestionRun,
    zones: list[Zone],
    readings: dict[str, dict[str, Any]],
    source: str,
    is_simulated: bool,
) -> tuple[int, dict[str, int], str | None]:
    priority_counts = {"NORMAL": 0, "WATCH": 0, "WARNING": 0, "HIGH": 0}
    obs_date: str | None = None
    latest_rows: list[dict[str, Any]] = []
    history_rows: list[dict[str, Any]] = []

    for z in zones:
        reading = readings.get(z.zone_id)
        if reading is None:
            continue
        obs_date = obs_date or reading["observation_date"]
        susc_class = z.ml_susc_class or z.baseline_susc_class
        susc_source = "spatial_cv_rf" if z.ml_susc_class else "baseline_terrain_index"
        scored = score_zone_rainfall(
            r24_mm=reading["r24_mm"],
            r72_mm=reading["r72_mm"],
            cdf_pts=z.cdf_pts,
            r24_cdf=z.r24_cdf,
            r72_cdf=z.r72_cdf,
            susc_class=susc_class,
        )
        season = get_season_status(reading["observation_date"])
        priority_counts[scored["priority"]] = priority_counts.get(scored["priority"], 0) + 1

        latest_rows.append(
            {
                "zone_id": z.zone_id,
                "run_id": run.id,
                "observation_date": reading["observation_date"],
                "source": source,
                "is_simulated": is_simulated,
                "r24_mm": scored["r24_mm"],
                "r72_mm": scored["r72_mm"],
                "r24_forecast_mm": reading.get("r24_forecast_mm"),
                "pctl_r24": scored["pctl_r24"],
                "pctl_r72": scored["pctl_r72"],
                "pctl_effective": scored["pctl_effective"],
                "rainfall_severity": scored["rainfall_severity"],
                "susc_source": susc_source,
                "susc_class": susc_class,
                "priority": scored["priority"],
                "season_status": season["status"],
            }
        )
        history_rows.append(
            {
                "run_id": run.id,
                "zone_id": z.zone_id,
                "observation_date": reading["observation_date"],
                "source": source,
                "r24_mm": scored["r24_mm"],
                "r72_mm": scored["r72_mm"],
                "r24_forecast_mm": reading.get("r24_forecast_mm"),
                "priority": scored["priority"],
            }
        )

    if latest_rows:
        if is_postgres_engine(session.get_bind()):
            from sqlalchemy.dialects.postgresql import insert as dialect_insert
        else:
            from sqlalchemy.dialects.sqlite import insert as dialect_insert

        stmt_latest = dialect_insert(ZoneLatestStatus).values(latest_rows)
        update_latest = {
            c: stmt_latest.excluded[c] for c in latest_rows[0].keys() if c != "zone_id"
        }
        session.execute(
            stmt_latest.on_conflict_do_update(index_elements=["zone_id"], set_=update_latest)
        )

        stmt_hist = dialect_insert(RainfallHistory).values(history_rows)
        session.execute(
            stmt_hist.on_conflict_do_update(
                index_elements=["zone_id", "observation_date", "source"],
                set_={
                    "run_id": stmt_hist.excluded.run_id,
                    "r24_mm": stmt_hist.excluded.r24_mm,
                    "r72_mm": stmt_hist.excluded.r72_mm,
                    "r24_forecast_mm": stmt_hist.excluded.r24_forecast_mm,
                    "priority": stmt_hist.excluded.priority,
                },
            )
        )

    return len(latest_rows), priority_counts, obs_date


def run_ingestion(
    session: Session,
    *,
    simulate_preset: str | None = None,
    notify_on_high: bool = False,
) -> IngestionRun:
    """Execute one daily ingestion run with retries and last-good fallback."""
    t0 = time.monotonic()
    started = datetime.now(timezone.utc)
    zones = list(
        session.execute(
            select(Zone)
            .options(defer(Zone.geometry_simple_json))
            .order_by(Zone.zone_id)
        )
        .scalars()
        .all()
    )
    if not zones:
        raise RuntimeError("No zones found in database. Run `python -m app.seed` first.")

    is_simulated = bool(simulate_preset)
    source = f"simulated_preset_{simulate_preset.lower()}" if simulate_preset else SOURCE_OPEN_METEO

    run = IngestionRun(
        started_at=started,
        status="running",
        source=source,
        is_simulated=is_simulated,
        zones_expected=len(zones),
        zones_updated=0,
        fallback_used=False,
    )
    session.add(run)
    session.commit()
    session.refresh(run)

    try:
        if simulate_preset:
            key = simulate_preset.upper()
            if key not in RAIN_PRESETS:
                raise ValueError(f"Unknown simulation preset: {simulate_preset}")
            q = RAIN_PRESETS[key] * 100.0
            today = started.date().isoformat()
            readings = {
                z.zone_id: {
                    "observation_date": today,
                    "r24_mm": value_at_percentile(z.cdf_pts, z.r24_cdf, q),
                    "r72_mm": value_at_percentile(z.cdf_pts, z.r72_cdf, q),
                    "r24_forecast_mm": None,
                }
                for z in zones
            }
            meta: dict[str, Any] = {"simulated_preset": key, "percentile": q}
        else:
            readings, meta = fetch_open_meteo_for_zones(zones)

        coverage = len(readings) / len(zones)
        if coverage < MIN_COVERAGE_RATIO:
            raise RuntimeError(
                f"Incomplete rainfall coverage: {len(readings)}/{len(zones)} zones "
                f"({coverage:.1%}) — keeping last-good status."
            )

        updated, counts, obs_date = _upsert_scores(
            session=session,
            run=run,
            zones=zones,
            readings=readings,
            source=source,
            is_simulated=is_simulated,
        )
        run.status = "success" if updated == len(zones) else "partial"
        run.observation_date = obs_date
        run.zones_updated = updated
        run.fallback_used = False
        run.metadata_json = {**meta, "priority_counts": counts, "coverage": round(coverage, 4)}
        run.finished_at = datetime.now(timezone.utc)
        run.duration_ms = int((time.monotonic() - t0) * 1000)
        session.commit()
        session.refresh(run)

        logger.info(
            "Ingestion run id=%s status=%s source=%s date=%s updated=%d/%d counts=%s ms=%d",
            run.id,
            run.status,
            source,
            obs_date,
            updated,
            len(zones),
            counts,
            run.duration_ms,
        )

        if notify_on_high and not is_simulated and (counts.get("HIGH", 0) > 0 or counts.get("WARNING", 0) > 0):
            affected = counts.get("WARNING", 0) + counts.get("HIGH", 0)
            dispatch_alert(
                session,
                kind="rainfall_threshold",
                title=f"Arunachal Prototype: {affected} zones at WARNING/HIGH",
                message=(
                    f"Research prototype alert ({obs_date}, source: {source}). "
                    f"WARNING={counts.get('WARNING', 0)}, HIGH={counts.get('HIGH', 0)}. "
                    "Not an official warning service."
                ),
                affected_zones=affected,
                is_test=False,
                extra={"observation_date": obs_date, "counts": counts},
            )
        return run

    except Exception as exc:
        session.rollback()
        run = session.get(IngestionRun, run.id) or run
        run.status = "failed"
        run.fallback_used = True
        run.error_message = str(exc)[:1000]
        run.finished_at = datetime.now(timezone.utc)
        run.duration_ms = int((time.monotonic() - t0) * 1000)
        session.add(run)
        session.commit()
        session.refresh(run)
        logger.error("Ingestion run id=%s failed (last-good retained): %s", run.id, exc)
        return run
