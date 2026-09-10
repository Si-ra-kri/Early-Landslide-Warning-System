"""Build a less fragmented, evidence-traceable zoning layer for the demo UI.

This leaves the Phase 1C selected 737-zone research artifact untouched.  The
demo layer uses the sensitivity-tested 32.53 / 20 km² configuration, which
passes every validation check and requires no fallback merges.
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

from config import MAX_ZONE_AREA_KM2, MIN_ZONE_AREA_KM2, OUTPUT_DIR
from run_phase1c import build_zones_gdf
from zones.feature_aggregation import aggregate_cell_features
from zones.grid_1km import Grid1km
from zones.spatial_clustering import cluster_cells
from zones.state_boundaries import load_state_boundary
from zones.zone_consolidation import run_consolidation
from zones.zone_validation import validate_zones

OUT = OUTPUT_DIR / "zoning"
THRESHOLD = 32.53
MIN_AREA = 20.0


def main() -> None:
    boundary = load_state_boundary()
    grid = Grid1km(boundary)
    res = aggregate_cell_features(grid.valid, grid)
    adjacency = grid.adjacency()
    areas = grid.valid["area_km2"].to_numpy()
    baseline = cluster_cells(res["W"], adjacency, areas,
                             threshold=2.2, min_area_km2=MIN_ZONE_AREA_KM2,
                             max_area_km2=MAX_ZONE_AREA_KM2)
    demo = run_consolidation(res["W"], adjacency, baseline["labels"], areas,
                             threshold=THRESHOLD, min_area_km2=MIN_AREA,
                             max_area_km2=MAX_ZONE_AREA_KM2)
    report, summary = validate_zones(grid.valid, demo["labels"], adjacency,
                                     res["weights_used"], min_area_km2=MIN_AREA)
    zones = build_zones_gdf(grid.valid, demo["labels"], res["features"])
    zones.to_crs("EPSG:4326").to_file(OUT / "demo_zones_249.geojson", driver="GeoJSON")
    summary.to_csv(OUT / "demo_zone_summary_249.csv", index=False)
    metadata = {
        "purpose": "Presentation-oriented map layer; research final remains final_zones.geojson",
        "threshold": THRESHOLD,
        "min_area_km2": MIN_AREA,
        "n_zones": int(demo["n_zones"]),
        "similarity_merges": int(demo["n_similarity"]),
        "fallback_merges": int(demo["n_fallback"]),
        "validation_pass": bool(report["validation_pass"]),
        "checks": report["checks"],
    }
    (OUT / "demo_zones_249_metadata.json").write_text(json.dumps(metadata, indent=2), encoding="utf-8")
    print(json.dumps(metadata, indent=2))


if __name__ == "__main__":
    main()
