"""
1 km × 1 km analysis grid for the selected state.

LEVEL 1 of the zoning system.  The grid is built in a METRIC projected CRS
(kilometers-per-degree is not constant), then clipped to the real state
polygon.  Cells are identified by a stable lattice (row, col); adjacency for
the zone-level grouping (LEVEL 2) is derived from that lattice with either
4- or 8-neighbour connectivity.

CRS used:      config.STATE_PROJ_CRS (default UTM zone 46N for Arunachal)
Grid origin:   snapped to an integer multiple of the grid size
Coverage rule: a lattice cell is kept when its intersection area with the
               state polygon is >= GRID_MIN_AREA_FRACTION of the full cell.
"""
from __future__ import annotations

import logging

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import box

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    STATE_OF_INTEREST, STATE_PROJ_CRS, GRID_SIZE_METERS, GRID_MIN_AREA_FRACTION,
    CONNECTIVITY, OUTPUT_DIR,
)

log = logging.getLogger(__name__)


class Grid1km:
    """Level-1 metric grid: clipped 1 km cells with stable lattice coordinates."""

    def __init__(
        self,
        state_geometry: gpd.GeoDataFrame,
        state: str = STATE_OF_INTEREST,
        crs: str = STATE_PROJ_CRS,
        grid_size_m: int = GRID_SIZE_METERS,
        min_area_fraction: float = GRID_MIN_AREA_FRACTION,
        connectivity: int = CONNECTIVITY,
    ):
        self.state = state
        self.crs = crs
        self.grid_size_m = grid_size_m
        self.min_area_fraction = min_area_fraction
        self.connectivity = connectivity
        self.state_gdf = state_geometry.to_crs(crs)

        self.valid = self._build_grid()
        log.info(
            f"1 km grid built for {state}: {len(self.valid)} valid cells "
            f"({self.valid.area_km2.sum():.1f} km²) in CRS {crs}"
        )

    # ── construction ──────────────────────────────────────────────────────────

    def _lattice(self):
        """Snap the projected bbox to grid-size multiples and return (x0, y0,
        ncols, nrows) with rows increasing north→south, cols west→east."""
        minx, miny, maxx, maxy = self.state_gdf.total_bounds
        s = float(self.grid_size_m)
        x0 = np.floor(minx / s) * s
        y0 = np.floor(miny / s) * s
        ncols = int(np.ceil((maxx - x0) / s))
        nrows = int(np.ceil((maxy - y0) / s))
        return x0, y0, ncols, nrows

    def _build_grid(self) -> gpd.GeoDataFrame:
        x0, y0, ncols, nrows = self._lattice()
        s = float(self.grid_size_m)
        ymax = y0 + nrows * s
        self.x0, self.y0, self.ncols, self.nrows = x0, y0, ncols, nrows

        # Build lattice squares in the projected CRS.
        rows, cols = np.meshgrid(np.arange(nrows), np.arange(ncols), indexing="ij")
        boxes = [
            box(
                x0 + c * s,
                ymax - (r + 1) * s,
                x0 + (c + 1) * s,
                ymax - r * s,
            )
            for r, c in zip(rows.ravel(), cols.ravel())
        ]
        grid = gpd.GeoDataFrame(
            {"row": rows.ravel(), "col": cols.ravel()},
            geometry=boxes,
            crs=self.crs,
        )

        # Clip to the real state polygon, keeping cells above the area cutoff.
        state_poly = self.state_gdf.geometry.unary_union
        grid["geom_clipped"] = grid.geometry.intersection(state_poly)
        grid["area_m2"] = grid.geom_clipped.area
        area_ratio = grid["area_m2"] / (s * s)
        grid = grid[area_ratio >= self.min_area_fraction].copy()

        grid["cell_id"] = [f"C{i + 1:06d}" for i in range(len(grid))]
        grid["geometry"] = grid.geom_clipped
        grid = grid.drop(columns=["geom_clipped"])
        grid = grid.set_geometry("geometry").set_crs(self.crs)

        # WGS84 attachment attributes — centroid computed in the metric CRS,
        # then transformed to lat/lon (avoids geographic-CRS centroid error).
        proj_centroids = grid.geometry.representative_point()
        wgs_centroids = gpd.GeoSeries(proj_centroids, crs=self.crs).to_crs("EPSG:4326")
        grid["centroid_lon"] = wgs_centroids.x.values
        grid["centroid_lat"] = wgs_centroids.y.values
        grid["area_km2"] = grid["area_m2"] / 1e6
        grid["state"] = self.state
        grid["valid"] = True
        grid["crs_used"] = self.crs

        grid = grid[
            ["cell_id", "row", "col", "centroid_lon", "centroid_lat",
             "area_km2", "area_m2", "state", "valid", "crs_used", "geometry"]
        ]
        return grid.reset_index(drop=True)

    # ── lattice utilities ─────────────────────────────────────────────────────

    def cell_extent_proj(self, row: int, col: int):
        """Metric (xmin, ymin, xmax, ymax) of the FULL lattice cell (row, col)."""
        s = float(self.grid_size_m)
        ymax = self.y0 + self.nrows * s
        return (
            self.x0 + col * s,
            ymax - (row + 1) * s,
            self.x0 + (col + 1) * s,
            ymax - row * s,
        )

    def cell_geometry_proj(self, row: int, col: int):
        xmin, ymin, xmax, ymax = self.cell_extent_proj(row, col)
        return box(xmin, ymin, xmax, ymax)

    def _lattice_index(self):
        """row, col arrays aligned with self.valid."""
        return self.valid["row"].to_numpy(), self.valid["col"].to_numpy()

    # ── adjacency (used by spatial clustering + validation) ───────────────────

    def adjacency(self, connectivity: int | None = None) -> dict[int, set[int]]:
        """Lattice adjacency between valid cells.

        Returns dict cell_id → set of neighbour cell_ids, computed on the
        regular lattice so boundary-clipped polygons remain correctly linked.
        Uses 4- or 8-neighbourhood per config (default 8).
        """
        conn = self.connectivity if connectivity is None else connectivity
        if conn not in (4, 8):
            raise ValueError("connectivity must be 4 or 8")

        rows, cols = self._lattice_index()
        cell_ids = self.valid["cell_id"].to_numpy()
        id_of = {int(float(_id[1:])) - 1: _id for _id in cell_ids}  # keep strings
        pos = {int(_id[1:]) - 1: (int(r), int(c)) for _id, r, c in zip(cell_ids, rows, cols)}

        index_mask = np.full((self.nrows, self.ncols), -1, dtype=np.int64)
        for i, _id in enumerate(cell_ids):
            index_mask[int(rows[i]), int(cols[i])] = i

        adjacency: dict[int, set[int]] = {int(_id[1:]) - 1: set() for _id in cell_ids}

        if conn == 4:
            deltas = [(-1, 0), (1, 0), (0, -1), (0, 1)]
        else:
            deltas = [(-1, -1), (-1, 0), (-1, 1), (0, -1),
                      (0, 1), (1, -1), (1, 0), (1, 1)]

        for i, _id in enumerate(cell_ids):
            r, c = int(rows[i]), int(cols[i])
            for dr, dc in deltas:
                nr, nc = r + dr, c + dc
                if 0 <= nr < self.nrows and 0 <= nc < self.ncols:
                    j = index_mask[nr, nc]
                    if j >= 0:
                        adjacency[int(_id[1:]) - 1].add(int(cell_ids[j][1:]) - 1)

        return adjacency


def save_grid_geojson(grid: Grid1km, out_path: Path = OUTPUT_DIR / "zoning" / "state_grid_1km.geojson") -> Path:
    """Persist the grid to WGS84 GeoJSON without geometry doubling."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out = grid.valid.drop(columns=["area_m2", "row", "col"])
    out = out.to_crs("EPSG:4326")
    out.to_file(out_path, driver="GeoJSON")
    log.info("Grid GeoJSON saved -> %s (%s cells)", out_path, len(out))
    return out_path


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    from zones.state_boundaries import load_state_boundary
    boundary = load_state_boundary()
    g = Grid1km(boundary)
    print(g.valid.head())
    print("n cells:", len(g.valid), " area km2:", g.valid.area_km2.sum())
    adj = g.adjacency()
    print("mean neighbours:", np.mean([len(v) for v in adj.values()]))