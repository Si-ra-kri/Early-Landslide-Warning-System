"""
Approximate NE India state boundaries on the 0.1° IMERG grid.

Each state is divided into 5–6 geographic sub-zones by subdividing
its bounding box into a regular N×M grid strip pattern.

Grid coordinates are in (lat_idx, lon_idx) space corresponding to
GRID_LATS and GRID_LONS arrays from config.py:
  lat_idx 0  → 20.05°N (south edge of study domain)
  lat_idx 79 → 27.95°N (north edge)
  lon_idx 0  → 88.05°E (west edge)
  lon_idx 79 → 95.95°E (east edge)

State boundaries are approximate - for the prototype these bbox-based
zones are sufficient. Phase 2 should use actual district shapefiles
from Survey of India / Bhuvan for precise boundaries.
"""

from __future__ import annotations

# Each entry: (south_lat, north_lat, west_lon, east_lon) in degrees
# Source: approximate extents from Census of India / Bhuvan

STATE_BBOXES: dict[str, tuple[float, float, float, float]] = {
    # state_name: (south, north, west, east)
    "Assam":              (24.0, 28.0, 89.7, 96.0),
    "Meghalaya":          (25.0, 26.5, 89.8, 92.8),
    "Mizoram":            (21.9, 24.5, 92.2, 93.5),
    "Manipur":            (23.8, 25.7, 93.0, 94.8),
    "Nagaland":           (25.2, 27.1, 93.3, 95.3),
    "Arunachal Pradesh":  (26.6, 29.5, 91.5, 97.4),
    "Tripura":            (22.9, 24.5, 91.1, 92.4),
    "Sikkim":             (27.0, 28.2, 88.0, 89.0),
}

# Number of zones to create within each state
# Each state is subdivided into a grid of (n_lat_strips × n_lon_strips) zones
# chosen so total zones ≈ 5–6 per state
STATE_ZONE_GRID: dict[str, tuple[int, int]] = {
    # state: (n_lat_strips, n_lon_strips) → product = total zones
    "Assam":              (2, 3),   # 6 zones - large elongated state E-W
    "Meghalaya":          (2, 3),   # 6 zones
    "Mizoram":            (3, 2),   # 6 zones - tall N-S state
    "Manipur":            (2, 3),   # 6 zones
    "Nagaland":           (2, 3),   # 6 zones
    "Arunachal Pradesh":  (2, 3),   # 6 zones - largest state
    "Tripura":            (3, 2),   # 6 zones - tall state
    "Sikkim":             (3, 2),   # 6 zones - small but mountainous
}

# Semi-zone block size in grid cells (4×4 = 16 cells = 0.4°×0.4°)
SEMI_ZONE_BLOCK = 4   # cells per side

# ──────────────────────────────────────────────────────────────────────────────
# Real administrative boundaries for the spatial zoning system.
#
# The 0.1° bbox zones above are approximate and are kept only for backwards
# compatibility with the legacy screening pipeline.  The 1 km zoning system
# uses an actual state polygon loaded by load_state_boundary().
# ──────────────────────────────────────────────────────────────────────────────

import logging
from pathlib import Path

import geopandas as gpd

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import STATE_BOUNDARIES_DIR, AUTO_FETCH_BOUNDARY, STATE_OF_INTEREST

log = logging.getLogger(__name__)

# Well-known public India-state boundary sources (used only when the local
# boundary cache is empty).  Each entry: (name-prop columns to try, URL).
_STATE_GEOJSON_SOURCES = [
    # https://github.com/geohacker/india - full-res state polygons
    ("https://raw.githubusercontent.com/geohacker/india/master/state/india_state.geojson",
     ("NAME_1", "ST_NM", "st_nm", "name", "STATE", "state")),
    # https://github.com/datta07/INDIAN-STATES-GEOJSON
    ("https://raw.githubusercontent.com/datta07/INDIAN-STATES-GEOJSON/master/india_states.geojson",
     ("st_nm", "ST_NM", "NAME_1", "name", "STATE", "state")),
]


def _normalise(name: str) -> str:
    """Lowercase + collapse whitespace for fuzzy state-name matching."""
    return " ".join(str(name).lower().split())


def _match_rows(gdf: gpd.GeoDataFrame, state: str, candidates: tuple) -> gpd.GeoDataFrame:
    """Return rows of gdf whose name-ish property equals `state` (fuzzy)."""
    target = _normalise(state)
    for col in candidates:
        if col not in gdf.columns:
            continue
        mask = gdf[col].astype(str).map(_normalise) == target
        if mask.any():
            return gdf[mask].copy()
    # fall back to substring containment
    for col in candidates:
        if col not in gdf.columns:
            continue
        mask = gdf[col].astype(str).map(_normalise).str.contains(target)
        if mask.any():
            return gdf[mask].copy()
    return gdf.iloc[0:0].copy()


def load_state_boundary(
    state: str = STATE_OF_INTEREST,
    force: bool = False,
    auto_fetch: bool = AUTO_FETCH_BOUNDARY,
) -> gpd.GeoDataFrame:
    """Load the real administrative polygon for `state` (WGS84).

    Order of precedence:
      1. local cache: <DATA_DIR>/state_boundaries/<state>.geojson
      2. public India-state GeoJSON sources (downloaded once, cached)
      3. explicit FileNotFoundError - never an approximate bbox substitution.

    Returns a single-row GeoDataFrame with columns [state, geometry] in
    EPSG:4326.
    """
    STATE_BOUNDARIES_DIR.mkdir(parents=True, exist_ok=True)
    cache_path = STATE_BOUNDARIES_DIR / f"{state.replace(' ', '_').lower()}.geojson"

    if cache_path.exists() and not force:
        gdf = gpd.read_file(cache_path).to_crs("EPSG:4326")
        log.info("State boundary loaded from cache: %s", cache_path)
        return _as_state_frame(gdf, state)

    if not auto_fetch:
        raise FileNotFoundError(
            f"Boundary for '{state}' not cached at {cache_path} and AUTO_FETCH_BOUNDARY "
            f"is disabled. Place a GeoJSON/Shapefile there to enable zoning."
        )

    for url, candidates in _STATE_GEOJSON_SOURCES:
        try:
            frame = gpd.read_file(url).to_crs("EPSG:4326")
        except Exception as e:
            log.warning("Boundary source unavailable (%s): %s", url.split("/")[2], e)
            continue
        match = _match_rows(frame, state, candidates)
        if not match.empty:
            match = match.dissolve().reset_index(drop=True)
            match["state"] = state
            match = match[["state", "geometry"]]
            match.to_file(cache_path, driver="GeoJSON")
            log.info("State boundary fetched and cached for '%s' (%s rows).", state, len(match))
            return match

    raise FileNotFoundError(
        f"Could not obtain a real boundary polygon for '{state}' from any source. "
        f"Place an authoritative GeoJSON at {cache_path}."
    )


def _as_state_frame(gdf: gpd.GeoDataFrame, state: str) -> gpd.GeoDataFrame:
    if "state" not in gdf.columns:
        gdf["state"] = state
    if len(gdf) > 1:
        gdf = gdf.dissolve().reset_index(drop=True)
    gdf["state"] = state
    return gdf[["state", "geometry"]].to_crs("EPSG:4326")


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    b = load_state_boundary()
    print(b[["state"]].to_string())
    print("centroid:", b.geometry.centroid.iloc[0].coords[:])
    print("area km2:", b.to_crs("EPSG:32646").area.iloc[0] / 1e6)
