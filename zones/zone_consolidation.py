"""Phase 1C — meaningful zone consolidation (second-stage adjacent-zone merging).

Two-stage design
----------------
  Stage A (run_zoning_pipeline.py) produces the Phase 1B baseline: ~1,885
  contiguous, feature-similar 1 km zones (1 km Ward agglomeration).
  Stage B (this module) consolidates those zones hierarchically:

    1. Seed a ZoneClusterer with the baseline zones.  Each baseline zone
       becomes a single "super-cell" whose state is
           count = number of 1 km cells, 
           sum   = Σ cell feature vectors (weighted-standardised space),
           area  = sum of cell areas.
       The zone adjacency graph is contracted from the 1 km lattice:
       two zones are adjacent iff any two of their cells are lattice
       neighbours.
    2. Similarity merging — repeatedly merge the *adjacent* zone pair with the
       smallest Ward cost
           ΔW(a,b) = (n_a·n_b)/(n_a+n_b) · ‖m̄_a − m̄_b‖²
       while ΔW ≤ threshold (and combined area ≤ cap when supplied).
       Merges are adjacency-constrained only — two disconnected zones are
       never merged no matter how similar they look.
    3. Fallback merging — zones that remain below the minimum area are
       absorbed into their closest adjacent zone (smallest Ward cost) and
       recorded separately as *fallback* merges; they are not the primary
       consolidation mechanism.

The merged-zone mean is recomputed on every merge as count-weighted mean of
the merged populations, so the feature representation always reflects the
true cell population of the zone.

Because this reuses the exact Ward-cost zone machinery of level 2, the
consolidated zones remain contiguous, complete, and live in the same
environmental/rainfall feature space as the baseline.
"""
from __future__ import annotations

import logging

import numpy as np

from zones.spatial_clustering import ZoneClusterer

log = logging.getLogger(__name__)


def zone_adjacency(cell_adjacency: dict[int, set[int]],
                   cell_labels: np.ndarray) -> dict[int, set[int]]:
    """Reduce the cell lattice adjacency to a zone-level adjacency graph."""
    z_adj: dict[int, set[int]] = {}
    for cell, nbs in cell_adjacency.items():
        z = int(cell_labels[cell])
        z_adj.setdefault(z, set())
        for nb in nbs:
            zn = int(cell_labels[nb])
            if zn != z:
                z_adj[z].add(zn)
                z_adj.setdefault(zn, set()).add(z)
    return {z: s for z, s in z_adj.items() if s}


def seed_clusterer(W: np.ndarray, cell_labels: np.ndarray,
                   cell_adjacency: dict[int, set[int]],
                   areas_km2: np.ndarray,
                   threshold: float,
                   min_area_km2: float,
                   max_area_km2: float) -> ZoneClusterer:
    """Seed a Ward clusterer with the baseline zones (super-cells).

    W is the (N,K) weighted-standardised cell feature matrix; cell_labels
    map each cell to its baseline zone.  The returned clusterer's
    count/sum/mean/area/adjacency describe zones, so its merge routines
    operate at zone level.
    """
    n_init = int(np.max(cell_labels)) + 1
    count = np.bincount(cell_labels, minlength=n_init).astype(np.int64)
    sums = np.zeros((n_init, W.shape[1]), dtype=np.float64)
    np.add.at(sums, cell_labels, W.astype(np.float64))
    z_area = np.bincount(cell_labels, weights=areas_km2, minlength=n_init)

    adj = zone_adjacency(cell_adjacency, cell_labels)
    c = ZoneClusterer(sums, adj, z_area, threshold=threshold,
                      min_area_km2=min_area_km2, max_area_km2=max_area_km2)
    # Zone-level state: a seed is a whole baseline zone, not a single cell.
    c.count = count
    c.sum = sums
    c.mean = sums / count[:, None]
    c.z_area = z_area
    return c


def run_consolidation(W: np.ndarray, cell_adjacency: dict[int, set[int]],
                      baseline_labels: np.ndarray, areas_km2: np.ndarray,
                      threshold: float, min_area_km2: float,
                      max_area_km2: float = 4000.0) -> dict:
    """Second-stage consolidation of the baseline zones.

    Returns:
      labels         (N,) per-cell final zone index (compactly renumbered,
                     largest area first)
      n_zones
      n_similarity   how many similarity-driven merges were applied
      n_fallback     how many zone-merges were fallback (undersized) merges
      zone_meta      list of {zone_key, n_cells, area_km2} for active zones
    """
    c = seed_clusterer(W, baseline_labels, cell_adjacency, areas_km2,
                       threshold, min_area_km2, max_area_km2)
    n_sim = c.similarity_merge(max_area_km2=max_area_km2)
    n_fb = c.force_merge_small()

    zones = c.zone_summary()
    zones.sort(key=lambda z: -z["area_km2"])
    compact = {z["cluster_id"]: k for k, z in enumerate(zones)}
    zone_root = c.labels()                          # per baseline-zone root
    final = np.array([compact[zone_root[x]] for x in baseline_labels],
                     dtype=np.int64)
    return {
        "labels": final,
        "n_zones": len(zones),
        "n_similarity": int(n_sim),
        "n_fallback": int(n_fb),
        "zone_meta": zones,
    }


def within_between_stats(W: np.ndarray, labels: np.ndarray,
                         subset_masks: dict[str, np.ndarray] | None = None):
    """Homogeneity / separation of a partition over the (weighted) feature space.

    Computes pooled within-cluster variance and the between-cluster share of
    total variance (pseudo-R²) for the full feature set and for named feature
    subsets (e.g. rainfall vs environmental), returning per-subset values.

    subset_masks: {'name': boolean mask over W columns}.  If None, only the
    'all' subset is returned.
    """
    x = W.astype(np.float64)
    n = x.shape[0]
    global_mean = x.mean(axis=0)
    total_ss = float(((x - global_mean) ** 2).sum())

    zmax = int(labels.max()) + 1
    cnt = np.bincount(labels, minlength=zmax).astype(np.float64)
    sums = np.zeros((zmax, x.shape[1]), dtype=np.float64)
    np.add.at(sums, labels, x)
    # within SS = Σ_cells ‖x − m_z‖² = Σ_z (Σ_cells x²) − Σ_z (S_z² / n_z)
    sq = (x ** 2).sum(axis=1)
    within_ss_all = float(sq.sum() - ((sums ** 2).sum(axis=1) / cnt).sum())
    between_ss = float(((sums - cnt[:, None] * global_mean) ** 2).sum(axis=1).sum())

    out: dict[str, dict] = {
        "all": {
            "within_ss": within_ss_all,
            "within_std": float(np.sqrt(within_ss_all / max(n - zmax, 1))),
            "between_ratio": float(between_ss / max(total_ss, 1e-12)),
        }
    }
    for name, mask in (subset_masks or {}).items():
        xs = x[:, mask]
        gm = xs.mean(axis=0)
        sqs = (xs ** 2).sum(axis=1)
        zsums = np.zeros((zmax, xs.shape[1]))
        np.add.at(zsums, labels, xs)
        wss = float(sqs.sum() - ((zsums ** 2).sum(axis=1) / cnt).sum())
        tss = float(((xs - gm) ** 2).sum())
        bss = float(((zsums - cnt[:, None] * gm) ** 2).sum())
        out[name] = {
            "within_ss": wss,
            "within_std": float(np.sqrt(wss / max(n - zmax, 1))),
            "between_ratio": float(bss / max(tss, 1e-12)),
        }
    return out