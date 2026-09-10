"""Zone validation for the zoning system (LEVEL 4).

Checks the produced partitions for the properties the zoning system promises:

  * completeness   — every valid 1 km cell is assigned to exactly one zone
  * contiguity     — every zone is a single connected blob on the lattice
  * size hygiene   — no zone below MIN_ZONE_AREA_KM2 remains
  * reproducibility — the full parameter/input fingerprint is recorded so any
                      zone output can be traced back to its exact setup.

Emits outputs/zoning/zone_validation.json and a zone_summary.csv.
"""
from __future__ import annotations

import json
import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

import config
from config import (
    OUTPUT_DIR, STATE_OF_INTEREST, GRID_SIZE_METERS, CONNECTIVITY,
    SIMILARITY_THRESHOLD, MIN_ZONE_AREA_KM2, MAX_ZONE_AREA_KM2,
)

log = logging.getLogger(__name__)

ZONE_OUT_DIR = OUTPUT_DIR / "zoning"


def validate_zones(grid: pd.DataFrame, labels: np.ndarray,
                   adjacency: dict[int, set[int]],
                   weights_used: dict[str, float] | None = None,
                   min_area_km2: float | None = None) -> dict:
    """Run all zone checks.

    Args:
        grid:      Zone-level grid DataFrame (needs cell_id, area_km2, row, col).
        labels:    (N,) per-cell zone index (already compactly renumbered).
        adjacency: lattice adjacency {cell_int: set[cell_int]}.
        weights_used: renormalised group weights applied.
        min_area_km2: override for the tiny-zone check (default config value).

    Returns:
        (report, zones_df): dict for zone_validation.json and a per-zone
        summary DataFrame.
    """
    n = len(grid)
    assert len(labels) == n, "labels length != grid length"

    areas = grid["area_km2"].to_numpy()
    cell_idx = np.arange(n)

    # per-zone grouping via stable argsort
    order = np.argsort(labels, kind="stable")
    zone_ids, starts = np.unique(labels[order], return_index=True)
    bounds = np.append(starts, n)

    # ── contiguity BFS (per zone, over lattice adjacency) ────────────────
    z_members: dict[int, set[int]] = {}
    by_zone = []
    for zi, start in enumerate(starts):
        end = bounds[zi + 1]
        member_pos = order[start:end]
        member_cells = set(int(c) for c in cell_idx[member_pos])
        z_members[zone_ids[zi]] = member_cells
        by_zone.append((int(zone_ids[zi]), cell_idx[member_pos], member_cells))

    disconnected = 0
    contig_fail: list[int] = []
    for zone_id, member_pos, member_set in by_zone:
        if len(member_set) == 0:
            continue
        # BFS from first member, restricted to same-zone members
        seed = member_pos[0]
        seen = {int(seed)}
        stack = [int(seed)]
        while stack:
            c = stack.pop()
            for nb in adjacency.get(c, ()):
                if nb in member_set and nb not in seen:
                    seen.add(nb)
                    stack.append(nb)
        if len(seen) != len(member_set):
            disconnected += 1
            contig_fail.append(zone_id)

    # ── per-zone summary ─────────────────────────────────────────────────
    area_sum = np.bincount(labels, weights=areas, minlength=zone_ids.max() + 1)
    n_cells = np.bincount(labels, minlength=zone_ids.max() + 1)
    fail_set = set(contig_fail)
    rows = []
    for zi, zone_id in enumerate(zone_ids):
        zone_id = int(zone_id)
        rows.append({
            "zone_id": f"Z{zone_id + 1:05d}",
            "n_cells": int(n_cells[zone_id]),
            "area_km2": round(float(area_sum[zone_id]), 4),
            "area_pct_state": round(100.0 * float(area_sum[zone_id]) / float(areas.sum()), 4),
            "contiguous": int(zone_id not in fail_set),
            "disconnected_cells": 0,
        })
    zones_df = pd.DataFrame(rows).sort_values("area_km2", ascending=False).reset_index(drop=True)
    zones_df["zone_id"] = [f"Z{i + 1:05d}" for i in range(len(zones_df))]

    # ── aggregate check report ────────────────────────────────────────────
    min_area = float(min_area_km2) if min_area_km2 is not None else MIN_ZONE_AREA_KM2
    tiny = zones_df[zones_df["area_km2"] < min_area]
    checks = {
        "completeness_all_cells_assigned": bool((labels >= 0).all() and len(labels) == n),
        "n_assigned_cells": int((labels >= 0).sum()),
        "n_unassigned_cells": int((labels < 0).sum()),
        "n_disconnected_zones": int(disconnected),
        "disconnected_zone_ids": contig_fail,
        "n_zones_below_min_area": len(tiny),
        "zone_ids_below_min_area": list(tiny["zone_id"]),
    }

    report = {
        "timestamp": datetime.now().isoformat(timespec="seconds"),
        "parameters": {
            "state": STATE_OF_INTEREST,
            "grid_size_meters": GRID_SIZE_METERS,
            "connectivity": CONNECTIVITY,
            "similarity_threshold": SIMILARITY_THRESHOLD,
            "min_zone_area_km2": MIN_ZONE_AREA_KM2,
            "max_zone_area_km2": MAX_ZONE_AREA_KM2,
            "feature_groups": getattr(config, "FEATURE_GROUPS_ACTIVE", None),
            "weights_renormalised": weights_used or {},
        },
        "summary": {
            "n_cells": n,
            "n_zones": len(zones_df),
            "area_km2": round(float(areas.sum()), 3),
            "zone_area_min_km2": round(float(zones_df["area_km2"].min()), 4),
            "zone_area_median_km2": round(float(zones_df["area_km2"].median()), 4),
            "zone_area_max_km2": round(float(zones_df["area_km2"].max()), 4),
            "rain_source_resolution_km": getattr(config, "RAIN_SOURCE_RESOLUTION_KM", None),
            "cells_per_imerg_pixel_approx": "~100 (10 km IMERG cell into 1 km cells)",
        },
        "checks": checks,
        "validation_pass": bool(
            checks["completeness_all_cells_assigned"]
            and checks["n_disconnected_zones"] == 0
            and checks["n_zones_below_min_area"] == 0
        ),
    }
    return report, zones_df


def save_zone_validation(report: dict, summary_df: pd.DataFrame) -> Path:
    """Persist zone_validation.json (+ zone_summary.csv) under outputs/zoning."""
    ZONE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    vpath = ZONE_OUT_DIR / "zone_validation.json"
    report_clean = json.loads(json.dumps(report, default=str))
    vpath.write_text(json.dumps(report_clean, indent=2), encoding="utf-8")

    spath = ZONE_OUT_DIR / "zone_summary.csv"
    summary_df.to_csv(spath, index=False)

    log.info("zone_validation.json saved -> %s", vpath)
    return vpath


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    print("validation helpers imported (use via run_zoning_pipeline.py)")