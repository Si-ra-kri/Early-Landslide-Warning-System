"""
Terrain feature derivation from NASADEM 0.1° resampled grid.

Derived features:
  - elevation        (m)
  - slope            (degrees)
  - aspect_sin       (sin of aspect → encodes N/S component)
  - aspect_cos       (cos of aspect → encodes E/W component)
  - curvature        (plan + profile, Laplacian approximation)
  - twi              (Topographic Wetness Index)

All outputs are 2-D arrays [80, 80], row0=South (lat 20.05°N).
"""

from __future__ import annotations

import logging
from pathlib import Path

import numpy as np

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import GRID_RES_DEG, OT_NODATA, CACHE_DEM

log = logging.getLogger(__name__)

# Approximate metres per degree at study region centroid (~24°N)
M_PER_DEG_LAT = 111_000.0
M_PER_DEG_LON = 111_000.0 * np.cos(np.radians(24.0))
CELL_SIZE_M   = GRID_RES_DEG * M_PER_DEG_LAT   # ~11,100 m at 0.1°


# ─── Slope ────────────────────────────────────────────────────────────────────

def compute_slope(elev: np.ndarray) -> np.ndarray:
    """
    Slope in degrees using central-difference finite differences.

    Args:
        elev: 2-D array [nlat, nlon] in metres.

    Returns:
        slope_deg: 2-D array in degrees [0°, 90°].
    """
    # dz/dx (E-W gradient) — use nlon cell size
    dzdx = np.gradient(elev, CELL_SIZE_M, axis=1)
    # dz/dy (N-S gradient) — use nlat cell size
    dzdy = np.gradient(elev, CELL_SIZE_M, axis=0)
    slope_rad = np.arctan(np.sqrt(dzdx**2 + dzdy**2))
    return np.degrees(slope_rad)


# ─── Aspect ───────────────────────────────────────────────────────────────────

def compute_aspect(elev: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """
    Aspect encoded as sin and cos to avoid 0°/360° discontinuity.

    Returns:
        (aspect_sin, aspect_cos): each 2-D array in [-1, 1].
        aspect_sin > 0 → south-facing; aspect_cos > 0 → east-facing.
    """
    dzdx = np.gradient(elev, CELL_SIZE_M, axis=1)
    dzdy = np.gradient(elev, CELL_SIZE_M, axis=0)
    # Azimuth measured clockwise from North
    aspect_rad   = np.arctan2(dzdx, -dzdy)      # [-π, π]
    aspect_sin   = np.sin(aspect_rad)
    aspect_cos   = np.cos(aspect_rad)
    return aspect_sin, aspect_cos


# ─── Curvature ────────────────────────────────────────────────────────────────

def compute_curvature(elev: np.ndarray) -> np.ndarray:
    """
    Mean curvature via Laplacian (d²z/dx² + d²z/dy²).
    Positive → convex (diverging flow); negative → concave (converging, higher risk).

    Returns:
        curvature: 2-D array, units m⁻¹.
    """
    d2zdx2 = np.gradient(np.gradient(elev, CELL_SIZE_M, axis=1), CELL_SIZE_M, axis=1)
    d2zdy2 = np.gradient(np.gradient(elev, CELL_SIZE_M, axis=0), CELL_SIZE_M, axis=0)
    return d2zdx2 + d2zdy2


# ─── Topographic Wetness Index ────────────────────────────────────────────────

def compute_twi(elev: np.ndarray) -> np.ndarray:
    """
    Topographic Wetness Index: TWI = ln(A / tan(β))
    where A = upslope contributing area proxy, β = slope.

    At 0.1° resolution a proper flow-accumulation is expensive.
    We use a proxy: A ≈ cell_area / tan(slope) (local approximation).
    This captures relative wetness ranking between cells.

    Returns:
        twi: 2-D array (dimensionless, typically 2–20).
    """
    slope_deg = compute_slope(elev)
    slope_rad = np.radians(np.clip(slope_deg, 0.1, 89.9))   # avoid tan(0) and tan(90)
    cell_area = CELL_SIZE_M ** 2
    # Upslope area proxy: larger cells on shallower slopes → more accumulated water
    upslope_proxy = cell_area / np.tan(slope_rad)
    twi = np.log(upslope_proxy / CELL_SIZE_M)   # normalise by cell size
    return np.clip(twi, 0, 30)


# ─── Master Function ─────────────────────────────────────────────────────────

def extract_terrain_features(elev: np.ndarray) -> dict[str, np.ndarray]:
    """
    Derive all terrain features from a 2-D elevation array.

    Args:
        elev: 2-D array [nlat, nlon] in metres (NaN where no-data).

    Returns:
        dict with keys:
          elevation, slope, aspect_sin, aspect_cos, curvature, twi
        Each is a 2-D array matching elev's shape.
    """
    # Replace NaN with interpolated neighbour for gradient computation
    mask   = np.isnan(elev)
    elev_f = _fill_nan(elev)

    slope       = compute_slope(elev_f)
    asp_sin, asp_cos = compute_aspect(elev_f)
    curvature   = compute_curvature(elev_f)
    twi         = compute_twi(elev_f)

    # Re-apply original NaN mask to all outputs
    features = {
        "elevation":   elev_f,
        "slope":       slope,
        "aspect_sin":  asp_sin,
        "aspect_cos":  asp_cos,
        "curvature":   curvature,
        "twi":         twi,
    }
    for k in features:
        features[k][mask] = np.nan

    log.info(
        f"Terrain features extracted — "
        f"slope max={slope[~mask].max():.1f}°, "
        f"TWI mean={twi[~mask].mean():.2f}"
    )
    return features


def flatten_terrain_features(features: dict[str, np.ndarray]) -> dict[str, np.ndarray]:
    """
    Flatten 2-D terrain feature grids to 1-D vectors (grid-cell order: row-major).
    Returns same keys but each value is shape (n_cells,).
    """
    return {k: v.flatten() for k, v in features.items()}


# ─── Helper ──────────────────────────────────────────────────────────────────

def _fill_nan(arr: np.ndarray) -> np.ndarray:
    """
    Simple NaN fill using nearest valid neighbour (2-D).
    Used to avoid gradient artefacts at DEM edges.
    """
    from scipy.ndimage import label, distance_transform_edt
    out = arr.copy()
    nan_mask = np.isnan(arr)
    if not nan_mask.any():
        return out
    # Fill with nearest-neighbour
    idx = distance_transform_edt(nan_mask, return_distances=False, return_indices=True)
    out[nan_mask] = arr[tuple(idx[:, nan_mask])]
    return out


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    # Test with synthetic elevation
    np.random.seed(0)
    test_elev = np.random.uniform(500, 2000, (80, 80)).astype(np.float32)
    feats = extract_terrain_features(test_elev)
    for name, arr in feats.items():
        print(f"  {name:12s}: min={np.nanmin(arr):8.3f}  max={np.nanmax(arr):8.3f}  mean={np.nanmean(arr):8.3f}")
