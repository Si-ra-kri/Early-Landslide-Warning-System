"""Build the Phase 2C scenario data bundle.

Consumes the FINAL Phase 1 zones (final_grid_features.csv + final_zones.geojson)
and the cached IMERG-Daily series to emit:

  * frontend/public/data/scenario_zones.geojson  -> interactive map layer (737 zones)
  * frontend/public/data/scenario_meta.json      -> bands, matrix, presets, timeline,
                                                    credibility text, phase-2 statuses
  * outputs/scenario/scenario_zone_regime.csv    -> full regime + susceptibility table
  * outputs/scenario/scenario_summary.json       -> counts per preset + provenance

Run:  python build_scenario_data.py
"""

from __future__ import annotations

import json
import time
import numpy as np
import pandas as pd

import scenario_engine as se


def _build_geojson(meta: pd.DataFrame) -> dict:
    import geopandas as gpd
    final = gpd.read_file("outputs/zoning/final_zones.geojson").to_crs("EPSG:4326")

    by_id = {f.get("properties", {}).get("zone_id") or f.get("properties", {}).get("ZONE_ID"): f
             for f in final.__geo_interface__["features"]}

    geojson = {"type": "FeatureCollection", "features": []}
    for zid, row in meta.iterrows():
        geo = by_id.get(zid)
        if geo is None:
            raise KeyError(f"zone {zid} not found in final_zones.geojson")
        props = {
            "zone_id": zid,
            "area_km2": round(float(row["area_km2"]), 2),
            "n_cells": int(row["n_cells"]),
            "centroid_lon": float(row["centroid_lon"]),
            "centroid_lat": float(row["centroid_lat"]),
            "dem_elev_m": round(float(row["dem_elev_m"]), 1),
            "dem_slope_deg": round(float(row["dem_slope_deg"]), 2),
            "dem_tri": round(float(row["dem_tri"]), 1),
            "rain_mean": round(float(row["rain_mean"]), 3),
            "rain_cv": round(float(row["rain_cv"]), 3),
            "geology_class": row["geology_class"],
            "susc_score": round(float(row["susc_score"]), 3),
            "susc_class": row["susc_class"],
            "r24_p50": round(float(row["r24_p50"]), 1),
            "r24_p75": round(float(row["r24_p75"]), 1),
            "r24_p90": round(float(row["r24_p90"]), 1),
            "r24_p95": round(float(row["r24_p95"]), 1),
            "r24_p99": round(float(row["r24_p99"]), 1),
            "r72_p50": round(float(row["r72_p50"]), 1),
            "r72_p75": round(float(row["r72_p75"]), 1),
            "r72_p90": round(float(row["r72_p90"]), 1),
            "r72_p95": round(float(row["r72_p95"]), 1),
            "r24_cdf": [float(v) for v in row["r24_cdf"]],
            "r72_cdf": [float(v) for v in row["r72_cdf"]],
            "cdf_pts": [float(v) for v in row["cdf_pts"]],
        }
        geojson["features"].append({
            "type": "Feature",
            "geometry": geo["geometry"],
            "properties": props,
        })
    return geojson


def _preset_summary(meta: pd.DataFrame) -> dict:
    out = {}
    order = ["NORMAL", "WATCH", "WARNING", "HIGH"]
    for preset_key, q in se.RAIN_PRESETS.items():
        r24 = np.array([se.value_at(row["cdf_pts"], row["r24_cdf"], q * 100)
                        for _, row in meta.iterrows()])
        r72 = np.array([se.value_at(row["cdf_pts"], row["r72_cdf"], q * 100)
                        for _, row in meta.iterrows()])
        r24_mm = np.asarray(r24)
        r72_mm = np.asarray(r72)
        res = se.classify_zone(r24_mm, r72_mm, meta)
        counts = {k: int((res["priority"] == k).sum()) for k in order}
        sev_counts = {k: int((res["severity"] == k).sum()) for k in order}
        out[preset_key] = {
            "percentile": q,
            "r24_mm_median": float(np.nanmedian(r24_mm)),
            "r72_mm_median": float(np.nanmedian(r72_mm)),
            "priority_counts": counts,
            "severity_counts": sev_counts,
        }
    return out


def main() -> None:
    t0 = time.time()
    print("Assembling zone meta (IMERG per-zone series over 2018-2022)...")
    meta = se.zone_meta_table()
    print(f"  loaded {len(meta)} zones in {time.time() - t0:.1f}s")

    out_dir = "outputs/scenario"
    import pathlib
    pathlib.Path(out_dir).mkdir(parents=True, exist_ok=True)
    pathlib.Path("frontend/public/data").mkdir(parents=True, exist_ok=True)

    keep = ["area_km2", "n_cells", "centroid_lon", "centroid_lat", "dem_elev_m",
            "dem_slope_deg", "dem_tri", "rain_mean", "rain_cv", "geology_class",
            "susc_score", "susc_class",
            "r24_p50", "r24_p75", "r24_p90", "r24_p95", "r24_p99",
            "r72_p50", "r72_p75", "r72_p90", "r72_p95"]
    csv_rows = meta[keep].copy()
    csv_rows.index.name = "zone_id"
    csv_rows.to_csv(f"{out_dir}/scenario_zone_regime.csv")

    geojson = _build_geojson(meta)
    with open("frontend/public/data/scenario_zones.geojson", "w", encoding="utf-8") as fh:
        json.dump(geojson, fh)

    preset_sum = _preset_summary(meta)
    smeta = se.scenario_meta()
    smeta["n_days"] = int(meta.attrs.get("n_days", 0))
    smeta["layer"] = {
        "name": "Final scenario zones (Phase 1C consolidated)",
        "n_zones": int(len(meta)),
        "source": "outputs/zoning/final_grid_features.csv + final_zones.geojson",
        "rain_years": se.RAIN_YEARS,
    }
    smeta["preset_summary"] = preset_sum
    with open("frontend/public/data/scenario_meta.json", "w", encoding="utf-8") as fh:
        json.dump(smeta, fh, indent=2)

    summary = {
        "n_zones": int(len(meta)),
        "n_days_rain_regime": smeta["n_days"],
        "presets": preset_sum,
        "credibility": smeta["credibility"],
    }
    with open(f"{out_dir}/scenario_summary.json", "w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=2)

    print(f"Wrote {out_dir}/scenario_zone_regime.csv")
    print(f"Wrote frontend/public/data/scenario_zones.geojson "
          f"({len(geojson['features'])} zones)")
    print(f"Wrote frontend/public/data/scenario_meta.json")
    print(f"Wrote {out_dir}/scenario_summary.json")
    print("\nPreset priority counts (737 zones, demonstration only):")
    for k, v in preset_sum.items():
        print(f"  {k:10s} P{q_to_p(v['percentile'])} | {v['priority_counts']}")


def q_to_p(q: float) -> str:
    return f"{int(round(q * 100))}"


if __name__ == "__main__":
    main()