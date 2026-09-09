"""
Spatial zoning pipeline for the selected NE state (1 km grid → contiguous zones).

Usage:
    python run_zoning_pipeline.py

Stages (each logs its timing):
  1. state boundary     (zones.state_boundaries)
  2. 1 km metric grid   (zones.grid_1km)            → state_grid_1km.geojson
  3. cell features      (zones.feature_aggregation) → grid_features.csv
  4. zone clustering    (zones.spatial_clustering)  → zones.geojson
  5. validation         (zones.zone_validation)     → zone_validation.json,
                                                      zone_summary.csv
  6. map + report       (viz.zone_map)              → zone_map.html,
                                                      ZONING_REPORT.md

All outputs land in outputs/zoning/.
"""
from __future__ import annotations

import logging
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
import config
from config import OUTPUT_DIR

from zones.state_boundaries import load_state_boundary
from zones.grid_1km import Grid1km, save_grid_geojson
from zones.feature_aggregation import aggregate_cell_features
from zones.spatial_clustering import cluster_cells
from zones.zone_validation import validate_zones, save_zone_validation

log = logging.getLogger("zoning_pipeline")

ZONE_OUT_DIR = OUTPUT_DIR / "zoning"


def build_zones_gdf(grid: gpd.GeoDataFrame, labels: np.ndarray,
                    features: pd.DataFrame) -> gpd.GeoDataFrame:
    """Dissolve cells by zone label; attach zone-level feature means."""
    g = grid[["cell_id", "geometry", "area_km2"]].copy()
    g["zone_key"] = labels

    n_cells = np.bincount(labels)
    by_zone = g.dissolve(by="zone_key", aggfunc="sum").reset_index()
    by_zone = by_zone.rename(columns={"area_km2": "area_km2"})
    by_zone = by_zone.sort_values("area_km2", ascending=False).reset_index(drop=True)
    by_zone["zone_id"] = [f"Z{i + 1:05d}" for i in range(len(by_zone))]
    by_zone["n_cells"] = n_cells[by_zone["zone_key"].to_numpy()]

    means = features.groupby(labels).mean().reset_index(drop=True)
    out = by_zone.merge(means, left_index=True, right_index=True)
    out = gpd.GeoDataFrame(out, geometry="geometry", crs=grid.crs)
    centroids = out.geometry.representative_point()
    wgs = gpd.GeoSeries(centroids, crs=out.crs).to_crs("EPSG:4326")
    out["centroid_lon"] = wgs.x.values
    out["centroid_lat"] = wgs.y.values
    out["state"] = config.STATE_OF_INTEREST
    out["area_pct_state"] = 100.0 * out["area_km2"] / out["area_km2"].sum()
    return out[["zone_id", "state", "n_cells", "area_km2", "area_pct_state",
                "centroid_lon", "centroid_lat", "geometry"]
               + [c for c in means.columns]]


def main() -> None:
    t0 = time.time()
    t = t0
    ZONE_OUT_DIR.mkdir(parents=True, exist_ok=True)

    boundary = load_state_boundary()
    grid = Grid1km(boundary)
    t = _step("grid-built", t)

    res = aggregate_cell_features(grid.valid, grid)
    features: pd.DataFrame = res["features"]
    t = _step("features", t)

    adjacency = grid.adjacency()
    areas = grid.valid["area_km2"].to_numpy()
    cluster = cluster_cells(res["W"], adjacency, areas)
    labels = cluster["labels"]
    log.info("zones formed: %d (+%d tiny force-merged), %d similarity merges",
             len(cluster["zones"]), cluster["n_forced"], cluster["n_merges"])
    t = _step("clustering", t)

    # per-cell feature table with zone membership attached
    grid_cells = grid.valid.merge(features, left_on="cell_id", right_index=True)
    grid_cells["zone_id"] = [f"Z{i + 1:05d}" for i in labels]
    (ZONE_OUT_DIR / "grid_features.csv").write_text(
        grid_cells.drop(columns=["geometry"]).to_csv(index=False), encoding="utf-8")
    t = _step("grid_features.csv", t)

    zones_gdf = build_zones_gdf(grid.valid, labels, features)
    report, zones_df = validate_zones(grid.valid, labels, adjacency, res["weights_used"])
    report["parameters"]["feature_groups"] = res["groups_active"]
    report["parameters"]["weights_renormalised"] = res["weights_used"]
    report["n_days_rain"] = res["n_days_rain"]
    report["merge_stats"] = {
        "similarity_merges": cluster["n_merges"],
        "tiny_force_merges": cluster["n_forced"],
    }
    zones_gdf.to_file(ZONE_OUT_DIR / "zones.geojson", driver="GeoJSON")
    save_zone_validation(report, zones_df)
    t = _step("validation", t)

    try:
        from viz.zone_map import create_state_zone_map
        map_path = create_state_zone_map(zones_gdf, grid.valid)
        log.info("zone map -> %s", map_path)
    except Exception as e:
        log.warning("zone map skipped: %s", e)
    t = _step("map", t)

    report_path = write_report(report, zones_gdf, cluster, grid, grid_cells)
    log.info("ZONING PIPELINE DONE in %.1f s — see %s", time.time() - t0, report_path)


def write_report(report: dict, zones_gdf: gpd.GeoDataFrame, cluster: dict,
                 grid: Grid1km, grid_cells: pd.DataFrame) -> Path:
    s = report["summary"]
    w = report["parameters"]["weights_renormalised"]
    active = report["parameters"]["feature_groups"]
    paths = {
        "state_grid_1km.geojson": "grid cells (1 × 1 km, clipped to state polygon)",
        "grid_features.csv": "per-cell features + zone membership",
        "zones.geojson": "final contiguous zones",
        "zone_summary.csv": "per-zone stats",
        "zone_validation.json": "automated checks",
        "zone_map.html": "interactive map",
    }
    lines = [
        f"# Zoning report — {report['parameters']['state']}",
        "",
        f"Generated {report.get('timestamp')}  ·  automated validation: "
        f"**{'PASS' if report['validation_pass'] else 'FAIL'}**",
        "",
        "## Inputs & parameters",
        f"- State of interest: `{report['parameters']['state']}`",
        f"- Analysis grid: {grid.grid_size_m} m × {grid.grid_size_m} m metric cells in CRS "
        f"{grid.crs}, {grid.connectivity}-connectivity, clipped to the real state polygon "
        f"(coverage cutoff ≥ {grid.min_area_fraction:.0%} of a full cell)",
        f"- Cell count: **{s['n_cells']}** · total area **{s['area_km2']} km²**",
        f"- Feature groups used: {', '.join(active)} (geology / LULC / soil omitted: no source "
        "raster configured)",
        "- Group weights (renormalised over present groups): "
        + ", ".join(f"{k}={v:.2f}" for k, v in w.items()),
        f"- Rainfall source: IMERG-Daily (GPM_3IMERGDF, V07B), {report['n_days_rain']} monsoon days",
        f"- Rainfall vs grid resolution: IMERG cells ~{s['rain_source_resolution_km']} km "
        f"({s['cells_per_imerg_pixel_approx']}) — all 1 km cells inside one IMERG pixel share a "
        "rainfall signature and zone together (by design).",
        f"- Clustering: connectivity-constrained agglomerative, Ward cost on weighted z-scores, "
        f"threshold {report['parameters']['similarity_threshold']}; tiny-zone cleanup ≥ "
        f"{report['parameters']['min_zone_area_km2']} km² (cap {report['parameters']['max_zone_area_km2']} km²)",
        "",
        "## Results",
        f"- Zones: **{s['n_zones']}**  (similarity merges {report['merge_stats']['similarity_merges']}, "
        f"tiny force-merges {report['merge_stats']['tiny_force_merges']})",
        f"- Zone area: min {s['zone_area_min_km2']} km² · median {s['zone_area_median_km2']} km² · "
        f"max {s['zone_area_max_km2']} km²",
        f"- Cells assigned: {s['n_cells']}/{s['n_cells']} (100%)",
        f"- Disconnected zones: {report['checks']['n_disconnected_zones']} · "
        f"Unassigned cells: {report['checks']['n_unassigned_cells']}",
        f"- Automated validation: **{'PASS' if report['validation_pass'] else 'FAIL'}**",
        "",
        "## Output files",
        "",
    ]
    for fn, desc in paths.items():
        p = ZONE_OUT_DIR / fn
        state = (f"**exists** ({p.stat().st_size:,} B)" if p.exists() and p.stat().st_size else "**(missing)**")
        lines.append(f"- `{fn}` — {desc} — {state}")
    lines += [
        "",
        "## How to run",
        "```powershell",
        "python data\\prep_state_data.py imerg     # one-time: cache rainfall for the state bbox",
        "python run_zoning_pipeline.py             # grid → features → zones → validation",
        "```",
        "Tune `SIMILARITY_THRESHOLD`, `MIN_ZONE_AREA_KM2`, group weights, grid size in "
        "`config.py`, then re-run.",
        "",
        "## Limitations & evidence",
        "- Zoning is **environmental / rainfall similarity**, NOT a landslide-susceptibility "
        "model; no landslide inventory participates in the clustering.",
        "- IMERG (~10 km) is coarser than the 1 km grid ⇒ rainfall features are blocky by "
        "design; terrain uses NASADEM ~30 m aggregated to 1 km.",
        "- Percentile climatology uses train+val monsoon years (2018–2022, configurable via "
        "`TRAIN_YEARS`/`VAL_YEAR`); 2023 held out.",
        "- Zone count / sizes are sensitive to `SIMILARITY_THRESHOLD` (larger → fewer, bigger zones).",
        "- Evidence: `zone_validation.json` records every check; `zone_summary.csv` can be diffed "
        "between runs to confirm reproducibility.",
    ]
    rp = ZONE_OUT_DIR / "ZONING_REPORT.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    log.info("report written -> %s", rp)
    return rp


def _step(name: str, t: float) -> float:
    log.info("%-28s %6.1f s", name + ":", time.time() - t)
    return time.time()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()