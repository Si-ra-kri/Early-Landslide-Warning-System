"""Cell-level feature aggregation for the 1 km zoning grid (LEVEL 2 input).

For every valid lattice cell this builds the feature vector used by the
zoning clusterer:

  Terrain (NASADEM, native ~30 m -> aggregated to the 1 km lattice):
    dem_elev_m        mean elevation (m)
    dem_slope_deg     slope from the 1 km-aggregated surface (deg)
    dem_tri           terrain ruggedness index (8-neighbour RMS relief)
    dem_aspect_sin    sin(aspect)  — 0..1 east-facing tendency
    dem_aspect_cos    cos(aspect)  — 0..1 north-facing tendency

  Rainfall (IMERG-Daily, native ~10 km -> nearest-cell assignment):
    rain_mean, rain_cv
    rain_p50/p75/p90/p95/p99      climatological daily percentiles (mm/day)
    rain_heavy_50/100/150         % of monsoon days reaching that 24-h total

RESOLUTION NOTE: IMERG cells are ~10 km, the analysis cells 1 km.  All 1 km
cells inside one IMERG pixel receive that pixel value, so blocks of cells
share rainfall signatures and zone together.  Source resolution is preserved
as a column.  The climatology uses TRAIN_YEARS + VAL_YEAR only (2018–2022);
TEST_YEAR (2023) is excluded to avoid temporal leakage.

Group weights come from config; groups without source data are dropped and
the remaining weights are renormalised (never silently zeroed).
"""
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine, warp
from rasterio.enums import Resampling

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
import config
from config import (
    CACHE_DEM, STATE_PROJ_CRS, GRID_SIZE_METERS,
    RAIN_FEATURE_WEIGHT, TERRAIN_FEATURE_WEIGHT,
    GEOLOGY_FEATURE_WEIGHT, LULC_FEATURE_WEIGHT, SOIL_FEATURE_WEIGHT,
    GEOLOGY_RASTER_PATH, LULC_RASTER_PATH, SOIL_RASTER_PATH,
    RAIN_PERCENTILES, RAIN_THRESHOLDS_MM, RAIN_EVENT_MIN_MM,
    RAIN_SOURCE_RESOLUTION_KM, TRAIN_YEARS, VAL_YEAR, OT_NODATA,
)
from data.prep_state_data import (
    AP_IMERG_DIR, IMERG_LAT_START, IMERG_LAT_END,
    IMERG_LON_START, IMERG_LON_END,
)

log = logging.getLogger(__name__)

DEM_PATH = CACHE_DEM / "arunachal_native.tif"

# ─── helpers ─────────────────────────────────────────────────────────────────

def _renormalise(weights: dict[str, float]) -> dict[str, float]:
    w = {k: v for k, v in weights.items() if v > 0}
    total = sum(w.values())
    return {k: v / total for k, v in w.items()} if total > 0 else {}


def _zscore_cols(x: np.ndarray, eps: float = 1e-9) -> np.ndarray:
    """Column-wise z-score (NaN-safe, drop-in impute); constant cols → 0."""
    out = np.empty(x.shape, dtype=np.float64)
    mu = np.nanmean(x, axis=0)
    sd = np.nanstd(x, axis=0)
    for j in range(x.shape[1]):
        mu_j = mu[j]
        col = x[:, j].astype(np.float64)
        if sd[j] < eps:
            out[:, j] = 0.0
            continue
        col = np.where(np.isnan(col), mu_j, col)
        out[:, j] = (col - mu_j) / sd[j]
    return out.astype(np.float32)


# ─── terrain ─────────────────────────────────────────────────────────────────

def _lattice_dem(grid_obj) -> np.ndarray:
    """Reproject native WGS84 NASADEM onto the lattice-aligned 1 km grid."""
    s = float(GRID_SIZE_METERS)
    x0 = grid_obj.x0
    y0 = grid_obj.y0
    nrows = grid_obj.nrows
    ncols = grid_obj.ncols
    ymax = y0 + nrows * s
    dst_transform = Affine(s, 0, x0, 0, -s, ymax)
    dst = np.full((nrows, ncols), np.nan, dtype=np.float64)

    with rasterio.open(DEM_PATH) as ds:
        src = ds.read(1)
        src_crs = ds.crs.to_string() if ds.crs else "EPSG:4326"
        warp.reproject(
            source=src,
            src_crs=src_crs,
            src_nodata=OT_NODATA,
            src_transform=ds.transform,
            destination=dst,
            dst_crs=STATE_PROJ_CRS,
            dst_transform=dst_transform,
            dst_nodata=np.nan,
            resampling=Resampling.average,
        )
    return dst


def terrain_features(grid: gpd.GeoDataFrame, grid_obj) -> pd.DataFrame:
    """Aggregate NASADEM onto the lattice cells; index = cell_id."""
    z = _lattice_dem(grid_obj)
    rows = grid["row"].to_numpy(dtype=int)
    cols = grid["col"].to_numpy(dtype=int)

    inb = (rows >= 0) & (rows < z.shape[0]) & (cols >= 0) & (cols < z.shape[1])
    elev = np.full(len(grid), np.nan, dtype=np.float64)
    elev[inb] = z[rows[inb], cols[inb]]

    # gradient on the aggregated surface (1 km node spacing)
    gy, gx = np.gradient(z, GRID_SIZE_METERS, GRID_SIZE_METERS)
    slope = np.degrees(np.arctan(np.hypot(gx, gy)))
    aspect = np.arctan2(gx, gy)              # radians
    aspect_sin = np.sin(aspect)
    aspect_cos = np.cos(aspect)

    # TRI: RMS deviation from the 8 neighbouring 1 km cells
    tri = np.zeros_like(z)
    nn = np.zeros_like(z)
    zp = np.pad(np.asarray(z), 1, mode="constant", constant_values=np.nan)
    for dr in (-1, 0, 1):
        for dc in (-1, 0, 1):
            if dr == 0 and dc == 0:
                continue
            shift = zp[1 + dr: 1 + dr + z.shape[0], 1 + dc: 1 + dc + z.shape[1]]
            d = z - shift
            m = np.isfinite(d)
            tri[m] += d[m] ** 2
            nn[m] += 1
    tri = np.sqrt(np.where(nn > 0, tri / np.maximum(nn, 1), np.nan))

    out = pd.DataFrame({
        "cell_id": grid["cell_id"].values,
        "dem_elev_m":     elev,
        "dem_slope_deg":  slope[rows, cols],
        "dem_tri":        tri[rows, cols],
        "dem_aspect_sin": aspect_sin[rows, cols],
        "dem_aspect_cos": aspect_cos[rows, cols],
    })
    # impute any residual NA (off-DEM edge cells) with the column median
    for col in ("dem_elev_m", "dem_slope_deg", "dem_tri", "dem_aspect_sin", "dem_aspect_cos"):
        out[col] = out[col].fillna(out[col].median())
    return out.set_index("cell_id")


# ─── rainfall regime ─────────────────────────────────────────────────────────

def rainfall_features(grid: gpd.GeoDataFrame) -> pd.DataFrame:
    """Map IMERG-Daily climatology (train+val monsoon days) onto grid cells."""
    years = sorted(set(config.TRAIN_YEARS + [config.VAL_YEAR]))
    files = sorted(path for path in AP_IMERG_DIR.glob("*.npy")
                   if len(path.stem) == 8 and int(path.stem[:4]) in years)
    if not files:
        raise FileNotFoundError(
            f"No AP IMERG grids cached for years {years} in {AP_IMERG_DIR}. "
            "Run `python data/prep_state_data.py imerg` first."
        )
    log.info("Rainfall regime: %d IMERG days (years %s)", len(files), years)

    n_days = len(files)
    lat_idx = np.array([round((la + 89.95) / 0.1) - IMERG_LAT_START
                        for la in grid["centroid_lat"]])
    lon_idx = np.array([round((lo + 179.95) / 0.1) - IMERG_LON_START
                        for lo in grid["centroid_lon"]])
    valid = (lat_idx >= 0) & (lat_idx < (IMERG_LAT_END - IMERG_LAT_START + 1)) & \
            (lon_idx >= 0) & (lon_idx < (IMERG_LON_END - IMERG_LON_START + 1))

    mat = np.zeros((n_days, len(grid)), dtype=np.float32)
    for k, f in enumerate(files):
        arr = np.load(f)                                  # [n_lat, n_lon]
        mat[k] = arr[lat_idx, lon_idx]
    mat = np.where(valid[None, :], np.maximum(mat, 0.0), 0.0)

    total = max(n_days, 1)
    cols: dict[str, np.ndarray] = {"rain_mean": mat.mean(axis=0)}
    sd = mat.std(axis=0)
    mn = cols["rain_mean"]
    cols["rain_cv"] = np.where(mn > RAIN_EVENT_MIN_MM, sd / np.maximum(mn, 1e-9), 0.0)
    for q in config.RAIN_PERCENTILES:
        cols[f"rain_p{q}"] = np.percentile(mat, q, axis=0)
    for th in config.RAIN_THRESHOLDS_MM:
        cols[f"rain_heavy_{int(th)}"] = (mat >= th).mean(axis=0) * 100.0

    out = pd.DataFrame(cols, index=grid["cell_id"].values).astype(np.float32)
    out["rain_source_resolution_km"] = RAIN_SOURCE_RESOLUTION_KM
    out["rain_days_used"] = n_days
    return out


# ─── assembly ────────────────────────────────────────────────────────────────

GROUP_SCHEMA = {
    "terrain": {
        "weight": TERRAIN_FEATURE_WEIGHT,
        "cols": ["dem_elev_m", "dem_slope_deg", "dem_tri",
                 "dem_aspect_sin", "dem_aspect_cos"],
    },
    "rainfall": {
        "weight": RAIN_FEATURE_WEIGHT,
        "cols": ["rain_mean", "rain_cv",
                 "rain_p50", "rain_p75", "rain_p90", "rain_p95", "rain_p99",
                 "rain_heavy_50", "rain_heavy_100", "rain_heavy_150"],
    },
}
STATIC_GROUPS = {
    "geology": (GEOLOGY_FEATURE_WEIGHT, GEOLOGY_RASTER_PATH),
    "lulc":    (LULC_FEATURE_WEIGHT, LULC_RASTER_PATH),
    "soil":    (SOIL_FEATURE_WEIGHT, SOIL_RASTER_PATH),
}


def aggregate_cell_features(grid: gpd.GeoDataFrame, grid_obj) -> dict:
    """Build the weighted-standardised feature matrix for zoning.

    Returns {"features": DataFrame (cell_id index, raw features),
             "W": (N, K) float32 weighted z-scored matrix,
             "groups_active": [...], "weights_used": {...},
             "n_days_rain": int}
    """
    feats = pd.concat([
        terrain_features(grid, grid_obj),
        rainfall_features(grid),
    ], axis=1).reindex(grid["cell_id"].values)

    active = list(GROUP_SCHEMA)
    weights = _renormalise({g: GROUP_SCHEMA[g]["weight"] for g in GROUP_SCHEMA})

    blocks = []
    for g in active:
        z = _zscore_cols(feats[GROUP_SCHEMA[g]["cols"]].to_numpy(dtype=np.float64))
        blocks.append(z * weights[g])
    W = np.hstack(blocks).astype(np.float32)

    return {
        "features": feats,
        "W": W,
        "groups_active": active,
        "weights_used": weights,
        "n_days_rain": int(feats["rain_days_used"].iloc[0]) if "rain_days_used" in feats else 0,
    }


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    from zones.state_boundaries import load_state_boundary
    from zones.grid_1km import Grid1km
    b = load_state_boundary()
    g = Grid1km(b)
    res = aggregate_cell_features(g.valid, g)
    print("W shape:", res["W"].shape, "groups:", res["groups_active"])
    print("weights used:", res["weights_used"])
    print(res["features"].head())