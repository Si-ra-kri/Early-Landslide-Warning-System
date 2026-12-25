"""Idempotent database seeder reading frontend/public/data/scenario_zones.geojson.

Usage:
    python -m app.seed
"""

from __future__ import annotations

import json
import logging
from pathlib import Path
from typing import Any

from shapely.geometry import MultiPolygon, Polygon, mapping, shape
from shapely.ops import unary_union
from sqlalchemy import text
from sqlalchemy.orm import Session

from app.config import get_settings
from app.db import SessionLocal, init_db, is_postgres_engine
from app.models import Zone

logger = logging.getLogger(__name__)


def _round_coords(obj: Any, decimals: int = 4) -> Any:
    if isinstance(obj, (list, tuple)):
        if len(obj) >= 2 and isinstance(obj[0], (int, float)) and isinstance(obj[1], (int, float)):
            return [round(float(obj[0]), decimals), round(float(obj[1]), decimals)]
        return [_round_coords(item, decimals) for item in obj]
    return obj


def _to_multipolygon(geom_dict: dict) -> MultiPolygon:
    geom = shape(geom_dict)
    if not geom.is_valid:
        geom = geom.buffer(0)
    if isinstance(geom, Polygon):
        return MultiPolygon([geom])
    if isinstance(geom, MultiPolygon):
        return geom
    polys = [g for g in getattr(geom, "geoms", []) if isinstance(g, (Polygon, MultiPolygon))]
    if not polys:
        raise ValueError(f"Unsupported geometry type for zone: {geom.geom_type}")
    merged = unary_union(polys)
    if isinstance(merged, Polygon):
        return MultiPolygon([merged])
    return merged


def simplify_geojson_geometry(geom_dict: dict, tolerance_deg: float) -> dict:
    """Topology-preserving simplification with coordinate rounding for fast mobile rendering."""
    geom = _to_multipolygon(geom_dict)
    if tolerance_deg > 0:
        simplified = geom.simplify(tolerance_deg, preserve_topology=True)
        if not simplified.is_empty and simplified.is_valid:
            geom = simplified
    raw = mapping(geom)
    raw["coordinates"] = _round_coords(raw["coordinates"], decimals=4)
    return raw


def _load_optional_ml_scores(path_str: str) -> tuple[dict[str, dict], str | None]:
    p = Path(path_str)
    if not p.exists():
        return {}, None
    payload = json.loads(p.read_text(encoding="utf-8"))
    version = payload.get("model_version")
    scores = payload.get("zones", {})
    return scores, version


def seed_database(
    session: Session,
    geojson_path: str | None = None,
    ml_scores_path: str | None = None,
    tolerance_deg: float | None = None,
    skip_if_seeded: bool = False,
) -> dict[str, int]:
    """Upsert all zones from scenario_zones.geojson idempotently using bulk writes."""
    settings = get_settings()
    gj_path = Path(geojson_path or settings.seed_geojson_path)
    tol = settings.simplify_tolerance_deg if tolerance_deg is None else tolerance_deg
    if not gj_path.exists():
        raise FileNotFoundError(f"Seed GeoJSON not found: {gj_path}")

    payload = json.loads(gj_path.read_text(encoding="utf-8"))
    features = payload.get("features", [])

    if skip_if_seeded:
        existing_count = int(session.execute(text("SELECT COUNT(*) FROM zones")).scalar_one())
        if existing_count >= len(features):
            logger.info("Zones already seeded (%d/%d); skipping re-seed.", existing_count, len(features))
            return {"inserted": 0, "updated": 0, "total": existing_count, "skipped": 1}

    ml_scores, ml_version = _load_optional_ml_scores(ml_scores_path or settings.ml_scores_path)
    pg = is_postgres_engine(session.get_bind())
    existing_ids = {row[0] for row in session.execute(text("SELECT zone_id FROM zones")).all()}

    rows: list[dict[str, Any]] = []
    geom_pairs: list[tuple[str, str]] = []
    inserted = 0
    updated = 0

    for feat in features:
        props = feat["properties"]
        zid = str(props["zone_id"])
        simple_geom = simplify_geojson_geometry(feat["geometry"], tol)
        ml_row = ml_scores.get(zid)
        if zid in existing_ids:
            updated += 1
        else:
            inserted += 1

        rows.append(
            {
                "zone_id": zid,
                "area_km2": float(props["area_km2"]),
                "n_cells": int(props["n_cells"]),
                "centroid_lon": float(props["centroid_lon"]),
                "centroid_lat": float(props["centroid_lat"]),
                "dem_elev_m": float(props["dem_elev_m"]),
                "dem_slope_deg": float(props["dem_slope_deg"]),
                "dem_tri": float(props["dem_tri"]),
                "rain_mean": float(props["rain_mean"]),
                "rain_cv": float(props["rain_cv"]),
                "geology_class": str(props["geology_class"]),
                "baseline_susc_score": float(props["susc_score"]),
                "baseline_susc_class": str(props["susc_class"]),
                "ml_susc_score": float(ml_row["score"]) if ml_row else None,
                "ml_susc_class": str(ml_row["class"]) if ml_row else None,
                "ml_model_version": ml_version if ml_row else None,
                "r24_p50": float(props["r24_p50"]),
                "r24_p75": float(props["r24_p75"]),
                "r24_p90": float(props["r24_p90"]),
                "r24_p95": float(props["r24_p95"]),
                "r24_p99": float(props["r24_p99"]),
                "r72_p50": float(props["r72_p50"]),
                "r72_p75": float(props["r72_p75"]),
                "r72_p90": float(props["r72_p90"]),
                "r72_p95": float(props["r72_p95"]),
                "r24_cdf": [float(v) for v in props["r24_cdf"]],
                "r72_cdf": [float(v) for v in props["r72_cdf"]],
                "cdf_pts": [float(v) for v in props["cdf_pts"]],
                "geometry_simple_json": simple_geom,
            }
        )
        if pg:
            geom_pairs.append((zid, _to_multipolygon(feat["geometry"]).wkt))

    if pg:
        from sqlalchemy.dialects.postgresql import insert as dialect_insert
    else:
        from sqlalchemy.dialects.sqlite import insert as dialect_insert

    batch_size = 50
    for i in range(0, len(rows), batch_size):
        chunk = rows[i : i + batch_size]
        stmt = dialect_insert(Zone).values(chunk)
        update_cols = {c: stmt.excluded[c] for c in chunk[0].keys() if c != "zone_id"}
        session.execute(
            stmt.on_conflict_do_update(index_elements=["zone_id"], set_=update_cols)
        )

    if pg and geom_pairs:
        for i in range(0, len(geom_pairs), 50):
            chunk = geom_pairs[i : i + 50]
            placeholders = ", ".join(f"(:z{k}, :w{k})" for k in range(len(chunk)))
            params: dict[str, Any] = {}
            for k, (zid, wkt) in enumerate(chunk):
                params[f"z{k}"] = zid
                params[f"w{k}"] = wkt
            session.execute(
                text(
                    "UPDATE zones AS z "
                    "SET geom = ST_Multi(ST_MakeValid(ST_GeomFromText(v.wkt, 4326))) "
                    f"FROM (VALUES {placeholders}) AS v(zone_id, wkt) "
                    "WHERE z.zone_id = v.zone_id"
                ),
                params,
            )

    session.commit()
    logger.info(
        "Seed complete: %d inserted, %d updated (%d total, ML scores: %s)",
        inserted,
        updated,
        len(features),
        ml_version or "none",
    )
    return {"inserted": inserted, "updated": updated, "total": len(features)}


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser(description="Seed Arunachal Pradesh zones into DB")
    parser.add_argument(
        "--skip-if-seeded",
        action="store_true",
        help="Skip full upsert if all zones already exist in DB (fast daily cron check)",
    )
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    init_db()
    with SessionLocal() as session:
        result = seed_database(session, skip_if_seeded=args.skip_if_seeded)
    print(json.dumps(result))


if __name__ == "__main__":
    main()
