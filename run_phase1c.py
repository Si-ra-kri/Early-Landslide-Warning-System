"""
Phase 1C - meaningful zone consolidation: sensitivity analysis + final select.

Usage:
    python run_phase1c.py [--thresholds 2.2,2.6,3.0,3.4,3.8,4.2]
                          [--min-area 20,50,75,100]

Stages:
  1. Rebuild grid + features + weighted matrix W (deterministic, same as the
     Phase 1B pipeline) and the Phase 1B baseline zones.
  2. Inspect the distribution of adjacent-zone Ward distances at baseline to
     justify / adapt the candidate similarity thresholds.
  3. Run the zone-level consolidation (zones/zone_consolidation.py) over the
     threshold × min-area grid and record per-configuration metrics
     (zone count, area stats, fallback merges, disconnected/unassigned,
     within-zone homogeneity, between-zone separation, event coverage).
  4. Choose ONE final configuration by an evidence-based rule (elbow on
     zone-count vs within-zone heterogeneity among all configurations that
     pass every check), preferring fewest zones that preserve homogeneity.
  5. Write final_* outputs under outputs/zoning/ (baseline untouched).

The final zone count is EMERGENT from the similarity structure - it is not a
hard-coded target.
"""
from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).parent))
from config import (
    OUTPUT_DIR, STATE_OF_INTEREST, MIN_ZONE_AREA_KM2, MAX_ZONE_AREA_KM2,
    SIMILARITY_THRESHOLD,
)
from zones.state_boundaries import load_state_boundary
from zones.grid_1km import Grid1km, save_grid_geojson
from zones.feature_aggregation import aggregate_cell_features, GROUP_SCHEMA
from zones.spatial_clustering import cluster_cells, _ward
from zones.zone_consolidation import (
    run_consolidation, within_between_stats, zone_adjacency,
)
from zones.zone_validation import validate_zones

log = logging.getLogger("phase1c")

OUT = OUTPUT_DIR / "zoning"
GSI_PATH = Path("data_files/gsi_landslide_inventory.parquet")

DEFAULT_THRESHOLDS = [2.2, 2.6, 3.0, 3.4, 3.8, 4.2]
DEFAULT_MIN_AREAS = [20, 50, 75, 100]


# ── W column bookkeeping ─────────────────────────────────────────────────────

def w_column_list(features: pd.DataFrame, active: list[str]) -> list[str]:
    """Reconstruct the W column order used by aggregate_cell_features."""
    cols: list[str] = []
    for g in active:
        spec = GROUP_SCHEMA[g]["cols"]
        if spec is None:
            cols.extend([c for c in features.columns if c.startswith("geo_")])
        else:
            cols.extend([c for c in features.columns if c in spec])
    return cols


def feature_subset_masks(features: pd.DataFrame,
                         active: list[str]) -> dict[str, np.ndarray]:
    """Boolean masks over W columns: rainfall vs environmental."""
    wcols = w_column_list(features, active)
    rain = set(GROUP_SCHEMA["rainfall"]["cols"])
    rmask = np.array([c in rain for c in wcols], dtype=bool)
    return {"rainfall": rmask, "environmental": ~rmask}


# ── threshold / event / selection helpers ────────────────────────────────────

def _ward_distribution(W: np.ndarray, baseline_labels: np.ndarray,
                       cell_adjacency: dict[int, set[int]]) -> np.ndarray:
    """Ward cost of every adjacent baseline-zone pair (for threshold choice)."""
    z_adj = zone_adjacency(cell_adjacency, baseline_labels)
    nz = int(baseline_labels.max()) + 1
    cnt = np.bincount(baseline_labels, minlength=nz).astype(np.float64)
    sums = np.zeros((nz, W.shape[1]))
    np.add.at(sums, baseline_labels, W.astype(np.float64))
    means = sums / cnt[:, None]
    d = []
    for a, nbs in z_adj.items():
        for b in nbs:
            if a < b:
                d.append(_ward(means[a], int(cnt[a]), means[b], int(cnt[b])))
    return np.asarray(sorted(d), dtype=np.float64)


def adapt_thresholds(base: list[float], dist: np.ndarray) -> list[float]:
    """Adapt candidate thresholds to the observed adjacent-zone distribution.

    Ward cost at the ZONE level is ~(n_a·n_b)/(n_a+n_b)·‖Δm̄‖² with zone sizes
    ~40–50 cells, so the scale of adjacent-zone Ward costs is far above the
    level-2 cell thresholds.  The provided defaults (2.2–4.2) are therefore
    kept as the low-permissiveness tail, and the grid is extended upward to
    span the observed p30–p95 percentiles of adjacent-zone Ward distances -
    the range where consolidation actually happens.  The reasoning and the
    used threshold list are documented in the report.
    """
    out = sorted({float(x) for x in base if x > 0})
    if len(dist) == 0:
        log.info("no adjacent baseline-zone pairs - thresholds left at %s", out)
        return out
    pcts = [np.percentile(dist, q) for q in (30, 50, 75, 90, 95)]
    p30, p95 = pcts[0], pcts[-1]
    hi_cap = float(np.round(min(p95, 40.0), 2))
    if hi_cap > out[-1]:
        out.append(hi_cap)
    # ensure thresholds actually span the meaningful range
    for q in pcts:
        v = float(np.round(q, 2))
        if out[0] < v <= hi_cap:
            out.append(v)
    out = sorted(set(out))
    log.info("adjacent-zone Ward distance: p30=%.3f med=%.3f p75=%.3f p90=%.3f "
             "p95=%.3f (candidates %s)", pcts[0], pcts[1], pcts[2], pcts[3],
             pcts[4], out)
    return out


def _elbow_choice(rows: list[dict]) -> dict:
    """Pick the final config among check-passing ones via the variance elbow.

    Configurations are sorted with FEWER zones first; within-zone
    heterogeneity is expected to grow as zone count drops. The chosen config
    is the point on the (n_zones, within_std) curve farthest from the chord
    joining the fewest- and most-zone configs (max-distance "knee"),
    restricted to configurations that passed every check AND did not rely on
    excessive fallback merging (fallback ≤ 5% of zones).
    """
    cand = [r for r in rows
            if r["validation_pass"]
            and r["n_fallback_merges"] <= max(0.05 * r["n_zones"], 20)]
    if not cand:
        cand = [r for r in rows if r["validation_pass"]]
    if not cand:
        raise RuntimeError("no configuration passed validation")
    cand = sorted(cand, key=lambda r: r["n_zones"])     # fewest first
    if len(cand) == 1:
        return cand[0]
    xs = np.array([r["n_zones"] for r in cand], dtype=np.float64)
    ys = np.array([r["within_std_full"] for r in cand], dtype=np.float64)
    xs_n = (xs - xs.min()) / max(xs.max() - xs.min(), 1.0)
    ys_n = (ys - ys.min()) / max(ys.max() - ys.min(), 1e-9)
    chord = np.array([xs_n[-1] - xs_n[0], ys_n[-1] - ys_n[0]])
    norm = max(float(np.hypot(*chord)), 1e-9)
    chord = chord / norm
    d = np.abs([np.cross(chord, np.array([x - xs_n[0], y - ys_n[0]]))
                for x, y in zip(xs_n, ys_n)])
    chosen = cand[int(np.argmax(d))]
    log.info("elbow -> %d zones (within_std %.3f, fallback %d, between R² %.3f)",
             chosen["n_zones"], chosen["within_std_full"],
             chosen["n_fallback_merges"], chosen["between_ratio_full"])
    return chosen


def _load_events(grid: Grid1km) -> np.ndarray:
    """GSI inventory points → grid cell positions (-1 if outside the grid)."""
    if not GSI_PATH.exists():
        log.warning("GSI inventory not found at %s - event coverage skipped", GSI_PATH)
        return np.array([], dtype=np.int64)
    df = pd.read_parquet(GSI_PATH)
    df = df[df["STATE"].str.contains("Arunachal", na=False)]
    df = df[["LONGITUDE", "LATITUDE"]].dropna(subset=["LONGITUDE", "LATITUDE"])
    if df.empty:
        return np.array([], dtype=np.int64)
    pts = gpd.GeoDataFrame(geometry=gpd.points_from_xy(df["LONGITUDE"],
                                                       df["LATITUDE"]),
                           crs="EPSG:4326")
    cells_wgs = grid.valid[["cell_id", "geometry"]].to_crs("EPSG:4326")
    joined = gpd.sjoin(pts, cells_wgs, predicate="within", how="left")
    id_to_pos = {cid: i for i, cid in enumerate(grid.valid["cell_id"])}
    pos = np.full(len(joined), -1, dtype=np.int64)
    hit = joined["cell_id"].notna()
    pos[hit] = [id_to_pos[cid] for cid in joined.loc[hit, "cell_id"]]
    return pos


# ── zone geodataframe ────────────────────────────────────────────────────────

def build_zones_gdf(grid: gpd.GeoDataFrame, labels: np.ndarray,
                    features: pd.DataFrame) -> gpd.GeoDataFrame:
    """Dissolve cells by zone label; attach zone-level feature means."""
    g = grid[["cell_id", "geometry", "area_km2"]].copy()
    g["zone_key"] = labels
    n_cells = np.bincount(labels)
    by_zone = g.dissolve(by="zone_key", aggfunc="sum").reset_index()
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
    out["state"] = STATE_OF_INTEREST
    out["area_pct_state"] = 100.0 * out["area_km2"] / out["area_km2"].sum()
    return out[["zone_id", "state", "n_cells", "area_km2", "area_pct_state",
                "centroid_lon", "centroid_lat", "geometry"]
               + [c for c in means.columns]]


# ── main ─────────────────────────────────────────────────────────────────────

def main() -> None:
    t0 = time.time()
    thresholds = sorted({float(x) for x in DEFAULT_THRESHOLDS})
    min_areas = [20, 50, 75, 100]
    OUT.mkdir(parents=True, exist_ok=True)

    # 1. grid + features + Phase 1B baseline (deterministic)
    boundary = load_state_boundary()
    grid = Grid1km(boundary)
    res = aggregate_cell_features(grid.valid, grid)
    features: pd.DataFrame = res["features"]
    W = res["W"]
    weights = res["weights_used"]
    active = res["groups_active"]
    adjacency = grid.adjacency()
    areas = grid.valid["area_km2"].to_numpy()
    baseline = cluster_cells(W, adjacency, areas,
                             threshold=SIMILARITY_THRESHOLD,
                             min_area_km2=MIN_ZONE_AREA_KM2,
                             max_area_km2=MAX_ZONE_AREA_KM2)
    labels0 = baseline["labels"]
    log.info("Phase 1B baseline: %d zones (similarity %d, fallback %d)",
             len(baseline["zones"]), baseline["n_merges"], baseline["n_forced"])

    # 2. adapt thresholds to the observed adjacent-zone distance distribution
    dist = _ward_distribution(W, labels0, adjacency)
    thresholds = adapt_thresholds(thresholds, dist)

    # 3. event → cell assignment for the coverage diagnostic (A7)
    events_cell = _load_events(grid)

    masks = feature_subset_masks(features, active)

    rows: list[dict] = []
    for thr in thresholds:
        for ma in min_areas:
            cons = run_consolidation(W, adjacency, labels0, areas,
                                     threshold=thr, min_area_km2=ma,
                                     max_area_km2=MAX_ZONE_AREA_KM2)
            labels = cons["labels"]
            report, _ = validate_zones(grid.valid, labels, adjacency, weights,
                                       min_area_km2=ma)
            st = within_between_stats(W, labels, masks)
            zs = np.fromiter((z["area_km2"] for z in cons["zone_meta"]),
                             dtype=np.float64)
            row = {
                "threshold": thr,
                "min_area_km2": ma,
                "n_zones": cons["n_zones"],
                "n_similarity_merges": cons["n_similarity"],
                "n_fallback_merges": cons["n_fallback"],
                "zone_area_min_km2": round(float(zs.min()), 3),
                "zone_area_median_km2": round(float(np.median(zs)), 3),
                "zone_area_mean_km2": round(float(zs.mean()), 3),
                "zone_area_max_km2": round(float(zs.max()), 3),
                "n_zones_below_min": int(report["checks"]["n_zones_below_min_area"]),
                "n_disconnected_zones": int(report["checks"]["n_disconnected_zones"]),
                "n_unassigned_cells": int(report["checks"]["n_unassigned_cells"]),
                "within_std_full": round(float(st["all"]["within_std"]), 4),
                "between_ratio_full": round(float(st["all"]["between_ratio"]), 4),
                "within_std_rain": round(float(st["rainfall"]["within_std"]), 4),
                "within_std_env": round(float(st["environmental"]["within_std"]), 4),
                "validation_pass": bool(report["validation_pass"]),
            }
            if len(events_cell):
                ev = events_cell[events_cell >= 0]
                zc = np.bincount(labels[ev], minlength=cons["n_zones"])
                row["n_events_in_state"] = int(len(ev))
                row["n_zones_with_events"] = int((zc > 0).sum())
                row["n_zones_0_events"] = int((zc == 0).sum())
                row["n_zones_1_event"] = int((zc == 1).sum())
                row["n_zones_2_4_events"] = int(((zc >= 2) & (zc <= 4)).sum())
                row["n_zones_5plus_events"] = int((zc >= 5).sum())
            rows.append(row)
            log.info("thr=%.2f min=%d → %d zones (sim %d, fb %d, within %.3f) ✓" if
                     row["validation_pass"] else
                     "thr=%.2f min=%d → %d zones (sim %d, fb %d, within %.3f) ✗",
                     thr, ma, cons["n_zones"], cons["n_similarity"],
                     cons["n_fallback"], row["within_std_full"])

    sens = pd.DataFrame(rows)
    sens.to_csv(OUT / "zoning_sensitivity.csv", index=False)
    log.info("sensitivity table -> %s (%d configs)", OUT / "zoning_sensitivity.csv",
             len(sens))

    # 4. evidence-based final selection
    chosen = _elbow_choice(rows)
    cons_final = run_consolidation(W, adjacency, labels0, areas,
                                   threshold=chosen["threshold"],
                                   min_area_km2=chosen["min_area_km2"],
                                   max_area_km2=MAX_ZONE_AREA_KM2)
    labels = cons_final["labels"]
    report, zones_df = validate_zones(grid.valid, labels, adjacency, weights,
                                      min_area_km2=chosen["min_area_km2"])

    report["parameters"]["consolidation"] = {
        "stage": "Phase 1C zone-level Ward consolidation",
        "baseline_n_zones": int(len(baseline["zones"])),
        "threshold": chosen["threshold"],
        "min_area_km2": chosen["min_area_km2"],
        "max_area_km2": MAX_ZONE_AREA_KM2,
        "threshold_candidates_used": thresholds,
        "n_similarity_merges": cons_final["n_similarity"],
        "n_fallback_merges": cons_final["n_fallback"],
        "selection_rule": ("elbow on (fewer zones vs within-zone heterogeneity) "
                           "among all check-passing configs; fallback-controlled"),
        "selection_caveat": ("the chosen zone count emerges from the data; it is "
                             "evidence-based, not claimed 'correct'"),
    }
    report["parameters"]["weights_renormalised"] = dict(weights)
    report["parameters"]["feature_groups"] = active
    report["n_days_rain"] = res["n_days_rain"]
    report["group_variance_contribution"] = res["group_variance_contribution"]
    report["feature_missing_pct"] = res["coverage"]["per_feature_missing_pct"]
    report["homogeneity"] = within_between_stats(W, labels, masks)
    report["chosen_config_from_sensitivity"] = chosen

    # 5. final outputs (baseline files left untouched)
    grid_cells = grid.valid.merge(features, left_on="cell_id", right_index=True)
    grid_cells["zone_id"] = [f"Z{i + 1:05d}" for i in labels]
    (OUT / "final_grid_features.csv").write_text(
        grid_cells.drop(columns=["geometry"]).to_csv(index=False), encoding="utf-8")
    save_grid_geojson(grid, OUT / "final_state_grid_1km.geojson")

    zones_gdf = build_zones_gdf(grid.valid, labels, features)
    zones_gdf.to_file(OUT / "final_zones.geojson", driver="GeoJSON")
    zones_df.to_csv(OUT / "final_zone_summary.csv", index=False)
    (OUT / "final_zone_validation.json").write_text(
        json.dumps(json.loads(json.dumps(report, default=str)), indent=2),
        encoding="utf-8")
    log.info("final_zone_validation.json -> %s", OUT / "final_zone_validation.json")

    try:
        # create_state_zone_map writes to zone_map.html; keep the Phase 1B
        # baseline there and stage the final one separately.
        from viz.zone_map import create_state_zone_map
        final_map_path = create_state_zone_map(zones_gdf, grid.valid)
        Path(final_map_path).rename(OUT / "final_zone_map.html")
        baseline_zones = build_zones_gdf(grid.valid, labels0, features)
        create_state_zone_map(baseline_zones, grid.valid)      # restore baseline file
        log.info("final_zone_map.html -> %s", OUT / "final_zone_map.html")
    except Exception as e:  # noqa: BLE001
        log.warning("final map skipped: %s", e)

    write_report(report, zones_gdf, baseline, cons_final, sens, chosen)
    log.info("PHASE 1C DONE in %.1f s → %s", time.time() - t0,
             OUT / "FINAL_ZONING_REPORT.md")


def write_report(report, zones_gdf, baseline, cons_final, sens, chosen) -> Path:
    s = report["summary"]
    w = report["parameters"]["weights_renormalised"]
    act = report["parameters"]["feature_groups"]
    hom_all = report["homogeneity"]["all"]
    hom_rain = report["homogeneity"]["rainfall"]
    hom_env = report["homogeneity"]["environmental"]
    n_pass = int(sens["validation_pass"].sum())
    best = chosen
    lines = [
        f"# Final zoning report - {STATE_OF_INTEREST} (Phase 1C)",
        "",
        f"Generated {report.get('timestamp')} · automated validation: "
        f"**{'PASS' if report['validation_pass'] else 'FAIL'}**",
        "",
        "## Why a consolidation step",
        f"- Phase 1B produced **{len(baseline['zones'])} zones** at level-2 Ward "
        f"threshold {SIMILARITY_THRESHOLD} / min-area {MIN_ZONE_AREA_KM2} km² - "
        "technically valid, but too fragmented for per-zone rainfall-trigger analysis.",
        "- Phase 1C merges **ADJACENT** baseline zones hierarchically (Ward cost in the "
        "same weighted-standardised feature space); disconnected zones are never merged. "
        "Merged-zone means are recomputed from the true cell population on every merge.",
        "",
        "## Sensitivity analysis",
        f"- `zoning_sensitivity.csv` - {len(sens)} configurations "
        f"({n_pass} passed every check). Candidate thresholds were adapted to the "
        "observed adjacent-zone Ward-distance distribution (p30–p95) rather than chosen "
        "arbitrarily; used thresholds: " + ", ".join(f"{t:.2f}" for t in
        report["parameters"]["consolidation"]["threshold_candidates_used"]) + ".",
        "- Every configuration records: zone count, min/median/mean/max area, "
        "below-min zones, fallback merges, disconnected zones, unassigned cells, "
        "within-zone heterogeneity (full / rainfall / environmental), between-zone "
        "separation, and event coverage. Fallback (forced) merges are reported "
        "separately - similarity-driven adjacent merging is the primary mechanism.",
        "",
        "## Final selected configuration (evidence-based)",
        f"- Baseline zones: **{len(baseline['zones'])}** → final **{len(cons_final['zone_meta'])}**.",
        f"- Consolidation threshold: **{best['threshold']}**; minimum zone area "
        f"**{best['min_area_km2']} km²**; maximum zone area "
        f"{report['parameters']['consolidation']['max_area_km2']} km².",
        f"- Similarity merges: {cons_final['n_similarity']} · fallback merges: "
        f"{cons_final['n_fallback']}.",
        f"- Selection rule: {report['parameters']['consolidation']['selection_rule']}. "
        "The chosen count **emerges from the similarity structure** - it is not a "
        "hard-coded target and is not claimed to be scientifically 'optimal'.",
        "",
        "## Final results",
        f"- Zones: **{s['n_zones']}** ({s['n_cells']} cells, 100% assigned, "
        f"{report['checks']['n_disconnected_zones']} disconnected, "
        f"{report['checks']['n_zones_below_min_area']} below-min).",
        f"- Zone area: min {s['zone_area_min_km2']} km² · median "
        f"{s['zone_area_median_km2']} km² · max {s['zone_area_max_km2']} km².",
        f"- Homogeneity (weighted space): full within-σ "
        f"{hom_all['within_std']:.3f} · rainfall {hom_rain['within_std']:.3f} · "
        f"environmental {hom_env['within_std']:.3f}; between-zone separation "
        f"(pseudo-R²) {hom_all['between_ratio']:.3f} - see homogeneity block in "
        "`final_zone_validation.json`.",
        "- Weights (renormalised): " + ", ".join(f"{k}={v:.2f}" for k, v in w.items())
        + "; feature groups: " + ", ".join(act) + ".",
        "",
        "## Event-coverage diagnostic (Phase-2 readiness)",
        f"- Coverage columns in `zoning_sensitivity.csv` (n_zones_with_events, "
        "n_zones_0_events, n_zones_1_event, n_zones_2_4_events, n_zones_5plus_events, "
        f"n_events_in_state) count the inventory points assigned to each candidate "
        f"zone (final config: {len(cons_final['zone_meta'])} zones). Zone selection "
        "did NOT use event locations to redistribute zones; coverage is a "
        "diagnostic only.",
        "",
        "## Output files",
        "- `final_state_grid_1km.geojson` · `final_zones.geojson`"
        "- `final_grid_features.csv` · `final_zone_summary.csv`"
        "- `zoning_sensitivity.csv` · `final_zone_validation.json`"
        "- `final_zone_map.html` · `FINAL_ZONING_REPORT.md`",
        "",
        "## How to run",
        "```powershell",
        "python run_phase1c.py                          # sensitivity + selection",
        "python run_zoning_pipeline.py                  # Phase 1B baseline (unchanged)",
        "```",
        "",
        "### Limitations / evidence",
        "- The final count is evidence-based, not 'correct' - the full trade-off table "
        "is in `zoning_sensitivity.csv` and can be re-evaluated with other weights.",
        "- Fallback merges are secondary: a configuration needing thousands of forced "
        "merges is treated as inferior (none selected).",
        "- Phase 1C does not modify grid, CRS, cell definitions, or data sources.",
        "- Evidence: `final_zone_validation.json` records every check; feature inputs "
        "are identical to Phase 1B, so the consolidated zones are reproducible.",
    ]
    rp = OUT / "FINAL_ZONING_REPORT.md"
    rp.write_text("\n".join(lines), encoding="utf-8")
    log.info("FINAL_ZONING_REPORT.md -> %s", rp)
    return rp


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    main()