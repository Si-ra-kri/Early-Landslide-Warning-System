"""Connectivity-constrained agglomerative zoning (LEVEL 2 → LEVEL 3).

Merges adjacent 1 km cells into contiguous, feature-similar zones.

Algorithm
---------
1. Start: every valid cell is its own zone.
2. Repeatedly merge the adjacent pair minimising the **Ward cost**
       ΔW(a,b) = (na·nb)/(na+nb) · ‖m̄a − m̄b‖²
   over the weighted-standardised feature space, while ΔW ≤ SIMILARITY_THRESHOLD.
   Adjacency comes from the 1 km lattice (config.CONNECTIVITY, default 8);
   only adjacent zones may merge, which guarantees every zone is a single
   connected blob (validated again in zone_validation).
3. Cleanup: zones smaller than MIN_ZONE_AREA_KM2 are force-merged into their
   most-similar neighbour (Ward cost, again restricted to adjacent zones),
   guarded by MAX_ZONE_AREA_KM2 so no single zone can run away.

Implementation notes
--------------------
The closest-pair search uses a lazy heap: every adjacent pair is (re)pushed
whenever either endpoint zone changes state, tagged with per-zone version
counters; stale entries are discarded on pop.  This keeps the running cost
near O(E log V) instead of O(V²).
"""
from __future__ import annotations

import heapq
import logging
from dataclasses import dataclass, field

import numpy as np

from config import (
    SIMILARITY_THRESHOLD, MIN_ZONE_AREA_KM2, MAX_ZONE_AREA_KM2,
)

log = logging.getLogger(__name__)


@dataclass(order=True)
class _Edge:
    d: float                      # ward cost
    a: int
    b: int
    va: int = field(compare=False)
    vb: int = field(compare=False)


def _ward(m1: np.ndarray, n1: int, m2: np.ndarray, n2: int) -> float:
    diff = m1 - m2
    return float((n1 * n2 / (n1 + n2)) * np.dot(diff, diff))


class ZoneClusterer:
    """Connectivity-constrained agglomerative clusterer over the lattice."""

    def __init__(self, W: np.ndarray, adjacency: dict[int, set[int]],
                 areas_km2: np.ndarray, threshold: float = SIMILARITY_THRESHOLD,
                 min_area_km2: float = MIN_ZONE_AREA_KM2,
                 max_area_km2: float = MAX_ZONE_AREA_KM2):
        self.n = W.shape[0]
        self.k = W.shape[1]
        self.adj = {i: set(nb) for i, nb in adjacency.items()}
        self.areas = np.asarray(areas_km2, dtype=np.float64)
        self.threshold = threshold
        self.min_area_km2 = min_area_km2
        self.max_area_km2 = max_area_km2

        # cluster state (index = cluster id; merged-away ids deactivated)
        self.count = np.ones(self.n, dtype=np.int64)
        self.sum = W.astype(np.float64).copy()
        self.mean = self.sum.copy()
        self.active = np.ones(self.n, dtype=bool)
        self.ver = np.zeros(self.n, dtype=np.int64)
        self.z_area = self.areas.copy()
        self.parent = np.arange(self.n, dtype=np.int64)   # union-find to cells

    # ── heap management ────────────────────────────────────────────────────

    def _push(self, heap, a: int, b: int) -> None:
        if not (self.active[a] and self.active[b]):
            return
        if b not in self.adj[a] and a not in self.adj[b]:
            return
        heapq.heappush(heap, _Edge(
            _ward(self.mean[a], self.count[a], self.mean[b], self.count[b]),
            a, b, self.ver[a], self.ver[b]))

    def _pop(self, heap) -> _Edge | None:
        """Return a fresh, authoritative edge or None if the heap is empty."""
        while heap:
            e = heapq.heappop(heap)
            if not (self.active[e.a] and self.active[e.b]):
                continue                      # one side merged away
            if e.va != self.ver[e.a] or e.vb != self.ver[e.b]:
                self._push(heap, e.a, e.b)    # stale → re-push current
                continue
            return e
        return None

    # ── core merge steps ───────────────────────────────────────────────────

    def _merge(self, a: int, b: int) -> int:
        """Merge zone b into zone a (a keeps its id); returns surviving id."""
        if not self.active[a] or not self.active[b] or a == b:
            return a
        nb = self.adj[b].copy()
        na = self.adj[a].copy()
        neigh = (na | nb) - {a, b}
        # a absorbs b (union-find: b's cells now root to a)
        self.count[a] += self.count[b]
        self.sum[a] += self.sum[b]
        self.mean[a] = self.sum[a] / self.count[a]
        self.z_area[a] += self.z_area[b]
        self.z_area[b] = 0.0
        self.active[b] = False
        self.parent[b] = a
        self.ver[a] += 1
        # adjacency contraction
        self.adj[a] = neigh
        for c in neigh:
            self.adj[c].discard(b)
            self.adj[c].add(a)
        self.adj[b] = set()
        return a

    def similarity_merge(self, max_area_km2: float | None = None) -> int:
        """Agglomerate while best adjacent Ward cost ≤ threshold. Returns merges done.

        When max_area_km2 is given, an adjacent pair whose combined area would
        exceed the cap is dropped permanently (a zone never shrinks, so such an
        edge can never become eligible again).  Used by the Phase 1C
        consolidation stage to avoid runaway zone growth.
        """
        heap: list[_Edge] = []
        cells = sorted(self.adj.keys())
        for i in cells:
            for j in self.adj[i]:
                if i < j:
                    self._push(heap, i, j)

        merges = 0
        while True:
            e = self._pop(heap)
            if e is None:
                break
            if e.d > self.threshold:
                # e is the current global-min adjacent cost → similarity done
                break
            if max_area_km2 is not None and \
                    self.z_area[e.a] + self.z_area[e.b] > max_area_km2:
                continue                    # oversize pair - never eligible again
            surv = self._merge(e.a, e.b)
            merges += 1
            for c in self.adj[surv]:
                if self.active[c]:
                    self._push(heap, surv, c)
        return merges

    def force_merge_small(self) -> int:
        """Absorb all zones below min_area_km2 into their closest adjacent zone.

        Runs repeated passes until no undersized zone remains (so adjacent
        tiny zones cannot leave each other behind) or no merge is possible.
        """
        merged = 0
        for _pass in range(self.n):
            small = [i for i in range(self.n)
                     if self.active[i] and self.z_area[i] < self.min_area_km2]
            if not small:
                break
            small.sort(key=lambda i: (self.z_area[i], i))
            pass_merged = 0
            for i in small:
                if not self.active[i]:
                    continue
                if self.z_area[i] >= self.min_area_km2:
                    continue
                # candidate neighbours ordered by current Ward cost
                cands = [c for c in self.adj[i] if self.active[c]]
                if not cands:
                    continue          # isolated tiny zone with no active neighbours
                cands.sort(key=lambda c: (_ward(self.mean[i], self.count[i],
                                                self.mean[c], self.count[c]),
                                          self.z_area[c]))
                chosen = None
                for c in cands:
                    if self.z_area[i] + self.z_area[c] <= self.max_area_km2:
                        chosen = c
                        break
                if chosen is None and cands:
                    chosen = cands[0]  # no cap-fitting neighbour → nearest anyway
                if chosen is None:
                    continue
                self._merge(min(i, chosen), max(i, chosen))
                merged += 1
                pass_merged += 1
            if pass_merged == 0 and any(
                    self.active[i] and self.z_area[i] < self.min_area_km2
                    for i in range(self.n)):
                log.warning("force_merge_small left %d undersized zones with no merge target",
                            sum(1 for i in range(self.n)
                                if self.active[i] and self.z_area[i] < self.min_area_km2))
                break
        return merged

    # ── extraction ─────────────────────────────────────────────────────────

    def labels(self) -> np.ndarray:
        """Per-cell zone id (find root of each cell's union-find chain)."""
        parent = self.parent
        for i in range(self.n):              # full path compression
            r = i
            while parent[r] != r:
                r = parent[r]
            while parent[i] != i:
                nxt = parent[i]
                parent[i] = r
                i = nxt
        return parent.copy()

    def zone_summary(self) -> list[dict]:
        out = []
        for i in range(self.n):
            if not self.active[i]:
                continue
            out.append({
                "cluster_id": i,
                "n_cells": int(self.count[i]),
                "area_km2": float(self.z_area[i]),
            })
        return out


def cluster_cells(W: np.ndarray, adjacency: dict[int, set[int]],
                  areas_km2: np.ndarray,
                  threshold: float = SIMILARITY_THRESHOLD,
                  min_area_km2: float = MIN_ZONE_AREA_KM2,
                  max_area_km2: float = MAX_ZONE_AREA_KM2) -> dict:
    """Run the full zoning merge and return cell→zone labels + summary.

    Returns:
      labels       (N,) int array mapping cell index → zone cluster id
      zones        list of {cluster_id, n_cells, area_km2}
      n_merges     how many similarity merges were applied
      n_forced     how many tiny zones were force-absorbed
    """
    c = ZoneClusterer(W, adjacency, areas_km2, threshold, min_area_km2, max_area_km2)
    n_sim = c.similarity_merge()
    n_for = c.force_merge_small()

    # renumber zones compactly (ordering: largest area first)
    zones = c.zone_summary()
    zones.sort(key=lambda z: -z["area_km2"])
    compact = {z["cluster_id"]: k for k, z in enumerate(zones)}
    labels = np.array([compact[x] for x in c.labels()], dtype=np.int64)

    return {"labels": labels, "zones": zones, "n_merges": n_sim, "n_forced": n_for}