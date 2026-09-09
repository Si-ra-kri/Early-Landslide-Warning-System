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

State boundaries are approximate — for the prototype these bbox-based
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
    "Assam":              (2, 3),   # 6 zones — large elongated state E-W
    "Meghalaya":          (2, 3),   # 6 zones
    "Mizoram":            (3, 2),   # 6 zones — tall N-S state
    "Manipur":            (2, 3),   # 6 zones
    "Nagaland":           (2, 3),   # 6 zones
    "Arunachal Pradesh":  (2, 3),   # 6 zones — largest state
    "Tripura":            (3, 2),   # 6 zones — tall state
    "Sikkim":             (3, 2),   # 6 zones — small but mountainous
}

# Semi-zone block size in grid cells (4×4 = 16 cells = 0.4°×0.4°)
SEMI_ZONE_BLOCK = 4   # cells per side
