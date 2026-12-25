"""Zone GeoJSON, detail inspection, and spatial point-in-zone lookup routes."""

from __future__ import annotations

import hashlib
import json
from typing import Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request, Response
from shapely.geometry import Point, shape
from sqlalchemy import select, text
from sqlalchemy.orm import Session

from app.db import get_db, is_postgres_engine
from app.models import RainfallHistory, Zone, ZoneLatestStatus
from app.schemas import ZoneDetail

router = APIRouter(prefix="/api/zones", tags=["zones"])


def _zone_props(z: Zone, st: ZoneLatestStatus | None) -> dict[str, Any]:
    susc_class = z.ml_susc_class or z.baseline_susc_class
    susc_score = z.ml_susc_score if z.ml_susc_score is not None else z.baseline_susc_score
    return {
        "zone_id": z.zone_id,
        "area_km2": z.area_km2,
        "n_cells": z.n_cells,
        "centroid_lon": z.centroid_lon,
        "centroid_lat": z.centroid_lat,
        "dem_elev_m": z.dem_elev_m,
        "dem_slope_deg": z.dem_slope_deg,
        "dem_tri": z.dem_tri,
        "rain_mean": z.rain_mean,
        "rain_cv": z.rain_cv,
        "geology_class": z.geology_class,
        "susc_score": susc_score,
        "susc_class": susc_class,
        "susc_source": "spatial_cv_rf" if z.ml_susc_class else "baseline_terrain_index",
        "baseline_susc_score": z.baseline_susc_score,
        "baseline_susc_class": z.baseline_susc_class,
        "ml_susc_score": z.ml_susc_score,
        "ml_susc_class": z.ml_susc_class,
        "r24_p50": z.r24_p50,
        "r24_p75": z.r24_p75,
        "r24_p90": z.r24_p90,
        "r24_p95": z.r24_p95,
        "r24_p99": z.r24_p99,
        "r72_p50": z.r72_p50,
        "r72_p75": z.r72_p75,
        "r72_p90": z.r72_p90,
        "r72_p95": z.r72_p95,
        "r24_cdf": z.r24_cdf,
        "r72_cdf": z.r72_cdf,
        "cdf_pts": z.cdf_pts,
        "live": _serialize_status(st) if st else None,
    }


def _serialize_status(st: ZoneLatestStatus) -> dict[str, Any]:
    return {
        "observation_date": st.observation_date,
        "source": st.source,
        "is_simulated": st.is_simulated,
        "r24_mm": st.r24_mm,
        "r72_mm": st.r72_mm,
        "r24_forecast_mm": st.r24_forecast_mm,
        "pctl_r24": st.pctl_r24,
        "pctl_r72": st.pctl_r72,
        "pctl_effective": st.pctl_effective,
        "rainfall_severity": st.rainfall_severity,
        "susc_source": st.susc_source,
        "susc_class": st.susc_class,
        "priority": st.priority,
        "season_status": st.season_status,
        "updated_at": st.updated_at.isoformat() if st.updated_at else None,
    }


@router.get("")
def list_zones_geojson(request: Request, response: Response, db: Session = Depends(get_db)):
    """Return all zones as a simplified EPSG:4326 GeoJSON FeatureCollection with ETag."""
    zones = list(db.execute(select(Zone).order_by(Zone.zone_id)).scalars().all())
    statuses = {
        s.zone_id: s for s in db.execute(select(ZoneLatestStatus)).scalars().all()
    }
    features = [
        {
            "type": "Feature",
            "geometry": z.geometry_simple_json,
            "properties": _zone_props(z, statuses.get(z.zone_id)),
        }
        for z in zones
    ]
    body = json.dumps(
        {"type": "FeatureCollection", "features": features},
        separators=(",", ":"),
    ).encode("utf-8")
    etag = f'"{hashlib.md5(body).hexdigest()}"'
    if request.headers.get("if-none-match") == etag:
        return Response(status_code=304, headers={"ETag": etag})

    return Response(
        content=body,
        media_type="application/geo+json",
        headers={
            "ETag": etag,
            "Cache-Control": "public, max-age=300",
        },
    )


@router.get("/lookup")
def lookup_zone(
    lat: float = Query(..., ge=20.0, le=32.0, description="Latitude in degrees"),
    lon: float = Query(..., ge=88.0, le=99.0, description="Longitude in degrees"),
    db: Session = Depends(get_db),
):
    """Spatial point-in-zone query (PostGIS ST_Contains when available, Shapely fallback)."""
    matched_id: str | None = None
    engine_used = "shapely_fallback"

    if is_postgres_engine(db.get_bind()):
        engine_used = "postgis_st_contains"
        row = db.execute(
            text(
                "SELECT zone_id FROM zones "
                "WHERE geom IS NOT NULL "
                "AND ST_Contains(geom, ST_SetSRID(ST_Point(:lon, :lat), 4326)) "
                "LIMIT 1"
            ),
            {"lat": lat, "lon": lon},
        ).first()
        if row:
            matched_id = row[0]
    else:
        pt = Point(lon, lat)
        for z in db.execute(select(Zone)).scalars().all():
            if shape(z.geometry_simple_json).contains(pt):
                matched_id = z.zone_id
                break

    if matched_id is None:
        raise HTTPException(
            status_code=404,
            detail="Point falls outside the 737 Arunachal Pradesh analysis zones.",
        )

    zone = db.get(Zone, matched_id)
    assert zone is not None
    status_row = db.get(ZoneLatestStatus, matched_id)
    return {
        "zone_id": zone.zone_id,
        "lookup_method": engine_used,
        "lat": lat,
        "lon": lon,
        "properties": _zone_props(zone, status_row),
    }


@router.get("/{zone_id}", response_model=ZoneDetail)
def get_zone(zone_id: str, db: Session = Depends(get_db)) -> ZoneDetail:
    z = db.get(Zone, zone_id)
    if z is None:
        raise HTTPException(status_code=404, detail=f"Zone '{zone_id}' not found")
    st = db.get(ZoneLatestStatus, zone_id)
    hist_rows = list(
        db.execute(
            select(RainfallHistory)
            .where(RainfallHistory.zone_id == zone_id)
            .order_by(RainfallHistory.observation_date.desc())
            .limit(14)
        )
        .scalars()
        .all()
    )
    return ZoneDetail(
        zone_id=z.zone_id,
        area_km2=z.area_km2,
        n_cells=z.n_cells,
        centroid_lon=z.centroid_lon,
        centroid_lat=z.centroid_lat,
        dem_elev_m=z.dem_elev_m,
        dem_slope_deg=z.dem_slope_deg,
        dem_tri=z.dem_tri,
        rain_mean=z.rain_mean,
        rain_cv=z.rain_cv,
        geology_class=z.geology_class,
        baseline_susc_score=z.baseline_susc_score,
        baseline_susc_class=z.baseline_susc_class,
        ml_susc_score=z.ml_susc_score,
        ml_susc_class=z.ml_susc_class,
        ml_model_version=z.ml_model_version,
        r24_p50=z.r24_p50,
        r24_p75=z.r24_p75,
        r24_p90=z.r24_p90,
        r24_p95=z.r24_p95,
        r24_p99=z.r24_p99,
        r72_p50=z.r72_p50,
        r72_p75=z.r72_p75,
        r72_p90=z.r72_p90,
        r72_p95=z.r72_p95,
        r24_cdf=z.r24_cdf,
        r72_cdf=z.r72_cdf,
        cdf_pts=z.cdf_pts,
        latest_status=_serialize_status(st) if st else None,
        recent_history=[
            {
                "observation_date": h.observation_date,
                "source": h.source,
                "r24_mm": h.r24_mm,
                "r72_mm": h.r72_mm,
                "r24_forecast_mm": h.r24_forecast_mm,
                "priority": h.priority,
            }
            for h in hist_rows
        ],
    )
