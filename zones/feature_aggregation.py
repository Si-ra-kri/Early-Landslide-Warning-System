"""Cell-level feature aggregation for the 1 km zoning grid (LEVEL 2 input).

For every valid lattice cell this builds the feature vector used by the
zoning clusterer:

  Terrain (NASADEM, native ~30 m -> aggregated to the 1 km lattice):
    dem_elev_m        mean elevation (m)
    dem_slope_deg     slope from the 1 km-aggregated surface (deg)
    dem_tri           terrain ruggedness index (8-neighbour RMS relief)
    dem_aspect_sin    sin(aspect)  - 0..1 east-facing tendency
    dem_aspect_cos    cos(aspect)  - 0..1 north-facing tendency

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

import json
import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
import rasterio
from rasterio import Affine, features, warp
from rasterio.enums import Resampling

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
import config
from config import (
    CACHE_DEM, STATE_PROJ_CRS, GRID_SIZE_METERS,
    RAIN_FEATURE_WEIGHT, TERRAIN_FEATURE_WEIGHT,
    GEOLOGY_FEATURE_WEIGHT, LULC_FEATURE_WEIGHT, SOIL_FEATURE_WEIGHT,
    GEOLOGY_RASTER_PATH, GEOLOGY_CLASS_LEGEND, LULC_RASTER_PATH,
    SOIL_DIR, SOIL_PROPERTIES,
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


# ─── LULC (ESA WorldCover v200, 10 m) ───────────────────────────────────────

# ESA WorldCover v200 discrete classes → aggregate land-cover output groups.
# Only cover types meaningful for landslide env. zoning are kept; remaining
# classes (nodata 0, snow/ice 70, herbaceous-free moss/lichen 100) contribute
# to neither group nor coverage.
LULC_GROUP_BY_CLASS = {
    10: 0,                                             # tree cover
    20: 1,                                             # shrubland
    30: 2,                                             # grassland
    40: 3,                                             # cropland
    50: 4,                                             # built-up
    60: 5,                                             # bare / sparse
    80: 6,                                             # permanent water
    90: 2,                                             # herbaceous wetland
    95: 0,                                             # mangrove
}
LULC_FRACTION_COLS = ["forest_fraction", "shrub_fraction", "grass_fraction",
                      "cropland_fraction", "bare_fraction",
                      "builtup_fraction", "water_fraction"]
LULC_BAND_ROWS = 2048       # 10 m rows processed per banded pass (memory bound)


def _cell_id_raster(grid: gpd.GeoDataFrame, ds) -> np.ndarray:
    """1-based cell-ID raster aligned to a dataset's native grid (no resample)."""
    shapes = ((geom, i + 1) for i, geom in enumerate(grid.geometry))
    return features.rasterize(
        shapes, out_shape=(ds.height, ds.width), transform=ds.transform,
        fill=0, dtype="int32", all_touched=False)


def lulc_features(grid: gpd.GeoDataFrame, grid_obj=None):
    """Per-cell land-cover class proportions from native 10 m pixels.

    The WorldCover clip is WGS84 while the lattice cells are metric (UTM), so
    every valid cell's full-lattice footprint is reprojected to WGS84 and
    rasterised band-by-band; class fractions are exact native-pixel counts
    inside each 1 km cell (no resampling).  Returns (DataFrame, coverage
    dict); empty DataFrame if the source is absent.
    """
    if not LULC_RASTER_PATH.exists():
        return pd.DataFrame(), {}

    lut = np.full(256, -1, dtype=np.int32)
    for c, gi in LULC_GROUP_BY_CLASS.items():
        lut[int(c)] = gi

    n = len(grid)
    k = len(LULC_FRACTION_COLS)
    rows = grid["row"].to_numpy(dtype=int)
    cols = grid["col"].to_numpy(dtype=int)

    if grid_obj is not None:
        geoms = [grid_obj.cell_geometry_proj(int(r), int(c))
                 for r, c in zip(rows, cols)]
        wgs = gpd.GeoSeries(geoms, crs=grid_obj.crs).to_crs("EPSG:4326")
    else:
        wgs = grid.geometry
    miny = np.array([g.bounds[1] for g in wgs.geometry])
    maxy = np.array([g.bounds[3] for g in wgs.geometry])
    shapes = [(g, i + 1) for i, g in enumerate(wgs.geometry)]

    cnt = np.zeros((n, k), dtype=np.float64)
    n_tot = np.zeros(n, dtype=np.float64)

    with rasterio.open(LULC_RASTER_PATH) as ds:
        h, w = ds.height, ds.width
        nodata = ds.nodata if ds.nodata is not None else 255
        for y0 in range(0, h, LULC_BAND_ROWS):
            y1 = min(y0 + LULC_BAND_ROWS, h)
            win = rasterio.windows.Window(0, y0, w, y1 - y0)
            arr = ds.read(1, window=win)
            tr = ds.window_transform(win)
            top = tr.f
            bottom = tr.f + tr.e * (y1 - y0)
            hit = (maxy > bottom) & (miny < top)
            idx = np.where(hit)[0]
            if len(idx) == 0:
                continue
            ids = features.rasterize(
                [shapes[i] for i in idx],
                out_shape=(y1 - y0, w), transform=tr,
                fill=0, dtype="int32", all_touched=False)
            gmap = lut[arr]

            cell = ids.ravel()
            grp = gmap.ravel()
            av = arr.ravel()
            px_ok = (cell > 0) & (av != nodata)
            n_tot += np.bincount(cell[px_ok], minlength=n + 1)[1:]
            ok = px_ok & (grp >= 0)
            lin = cell * k + grp                    # cell id is 1-based -> n*k..n*k+6 max
            cnt += np.bincount(lin[ok], minlength=(n + 1) * k).reshape(n + 1, k)[1:]

    frac = np.divide(cnt, n_tot[:, None],
                     out=np.full((n, k), np.nan, dtype=np.float32),
                     where=n_tot[:, None] > 0)
    out = pd.DataFrame(frac, columns=LULC_FRACTION_COLS,
                       index=grid["cell_id"].values).astype(np.float32)
    out["lulc_cover_fraction"] = np.divide(
        cnt.sum(axis=1), n_tot, out=np.full(n, np.nan, dtype=np.float32),
        where=n_tot > 0)
    cov = {
        "pct_missing": {c: float(np.isnan(out[c]).mean() * 100)
                        for c in LULC_FRACTION_COLS},
        "mean_cover_fraction": float(np.nanmean(out["lulc_cover_fraction"])),
        "n_cells_no_pixels": int((~np.isfinite(out["lulc_cover_fraction"])).sum()),
    }
    return out, cov


# ─── SOIL (SoilGrids 2.0, 250 m) ────────────────────────────────────────────

SOIL_PROPERTY_STEMS = list(SOIL_PROPERTIES.keys())
SOIL_FEATURE_COLS = [f"soil_{p}_mean" for p in SOIL_PROPERTY_STEMS]
# SoilGrids v2.0 raw integer codes → the units declared in config.SOIL_PROPERTIES
# (bdod stored in cg/cm3 → kg/m3; soc in dg/kg → g/kg; phh2o is pH×10 → pH).
SOIL_VALUE_SCALE = {
    "clay": 1.0, "sand": 1.0, "silt": 1.0,
    "bdod": 10.0, "soc": 0.1, "phh2o": 0.1,
}


def _soil_aggregate(prop: str, ids: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """Mean + valid-fraction of native 250 m pixels inside each 1 km cell."""
    path = SOIL_DIR / f"{prop}_0-30cm_utm.tif"
    with rasterio.open(path) as ds:
        vals = ds.read(1, masked=True).astype(np.float32).filled(np.nan).ravel()
    cell = ids.ravel()
    n = int(cell.max())
    ok_val = np.isfinite(vals) & (vals > 0)
    any_px = cell > 0
    n_total = np.bincount(cell[any_px], minlength=n + 1)[1:]
    sel = any_px & ok_val
    sums = np.bincount(cell[sel], weights=vals[sel], minlength=n + 1)[1:]
    cnt = np.bincount(cell[sel], minlength=n + 1)[1:]
    mean = np.divide(sums, cnt, out=np.full(n, np.nan, dtype=np.float32),
                     where=cnt > 0).astype(np.float32)
    cov = np.divide(cnt, n_total, out=np.zeros(n, dtype=np.float32),
                    where=n_total > 0).astype(np.float32)
    return mean, cov


def soil_features(grid: gpd.GeoDataFrame, grid_obj=None):
    """Per-cell 0–30 cm soil means + native-pixel coverage of each 1 km cell."""
    present = [p for p in SOIL_PROPERTY_STEMS if (SOIL_DIR / f"{p}_0-30cm_utm.tif").exists()]
    if not present:
        return pd.DataFrame(), {}
    with rasterio.open(SOIL_DIR / f"{present[0]}_0-30cm_utm.tif") as ref:
        ids = _cell_id_raster(grid, ref)

    cols: dict[str, np.ndarray] = {}
    cov_data: dict[str, float] = {}
    for p in present:
        mean, cov = _soil_aggregate(p, ids)
        cols[f"soil_{p}_mean"] = mean * SOIL_VALUE_SCALE.get(p, 1.0)
        cov_data[f"soil_{p}_coverage_pct"] = float(cov.mean() * 100)
    for p in SOIL_PROPERTY_STEMS:
        if p not in present:
            cols[f"soil_{p}_mean"] = np.nan
            cov_data[f"soil_{p}_coverage_pct"] = 0.0
    _, cov_all = _soil_aggregate(present[0], ids)
    cols["soil_coverage_0_30cm"] = cov_all

    out = pd.DataFrame(cols, index=grid["cell_id"].values).astype(np.float32)
    missing = {c: float(np.isnan(out[c]).mean() * 100)
               for c in SOIL_FEATURE_COLS if c in out}
    cov = {"pct_missing": missing, **cov_data}
    return out, cov


# ─── GEOLOGY (GLiM 0.5°, categorical → one-hot) ─────────────────────────────

def geology_features(grid: gpd.GeoDataFrame, grid_obj=None):
    """One-hot lithology classes sampled at cell centroids (native 0.5° px)."""
    if not GEOLOGY_RASTER_PATH.exists():
        return pd.DataFrame(), {}
    legend = json.loads(GEOLOGY_CLASS_LEGEND.read_text(encoding="utf-8"))
    code_of = {int(k): v["code"] for k, v in legend.items()}

    with rasterio.open(GEOLOGY_RASTER_PATH) as ds:
        nodata = ds.nodata
        samples = np.array([v[0] for v in ds.sample(
            zip(grid["centroid_lon"].values, grid["centroid_lat"].values))],
            dtype=np.int32).ravel()
    valid = (samples != nodata) & (samples != 15)     # 15 = GLiM "no data"
    codes = sorted({code_of.get(int(c), "unknown") for c in samples[valid]})
    names = np.asarray([code_of.get(int(c), "unknown") for c in samples])

    cols: dict[str, np.ndarray] = {}
    for code in codes:
        cols[f"geo_{code}"] = (names == code).astype(np.float32)
    cols["geology_coverage"] = valid.astype(np.float32)
    out = pd.DataFrame(cols, index=grid["cell_id"].values)
    cov = {
        "classes_present": codes,
        "pct_missing": float((~valid).mean() * 100),
    }
    return out, cov

# Coverage / bookkeeping columns that carry context but are NOT clustering
# similarity features (excluded from W).
COVERAGE_COLS = {
    "lulc": ["lulc_cover_fraction"],
    "soil": ["soil_coverage_0_30cm"],
    "geology": ["geology_coverage"],
}

GROUP_SCHEMA = {
    "terrain": {
        "weight": TERRAIN_FEATURE_WEIGHT,
        "cols": ["dem_elev_m", "dem_slope_deg", "dem_tri",
                 "dem_aspect_sin", "dem_aspect_cos"],
        "present": True,
        "builder": None,
    },
    "rainfall": {
        "weight": RAIN_FEATURE_WEIGHT,
        "cols": ["rain_mean", "rain_cv",
                 "rain_p50", "rain_p75", "rain_p90", "rain_p95", "rain_p99",
                 "rain_heavy_50", "rain_heavy_100", "rain_heavy_150"],
        "present": True,
        "builder": None,
    },
    "lulc": {
        "weight": LULC_FEATURE_WEIGHT,
        "cols": LULC_FRACTION_COLS,
        "present": LULC_RASTER_PATH.exists(),
        "builder": lulc_features,
    },
    "soil": {
        "weight": SOIL_FEATURE_WEIGHT,
        "cols": SOIL_FEATURE_COLS,
        "present": any((SOIL_DIR / f"{p}_0-30cm_utm.tif").exists()
                       for p in SOIL_PROPERTY_STEMS),
        "builder": soil_features,
    },
    "geology": {
        "weight": GEOLOGY_FEATURE_WEIGHT,
        "cols": None,                       # one-hot columns resolved at runtime
        "present": GEOLOGY_RASTER_PATH.exists(),
        "builder": geology_features,
    },
}


def aggregate_cell_features(grid: gpd.GeoDataFrame, grid_obj) -> dict:
    """Build the weighted-standardised feature matrix for zoning.

    Returns {"features": (N,K) raw feature DataFrame,
             "W": (N,K') float32 weighted z-scored matrix (similarity features
                  only - coverage/context columns excluded),
             "groups_active": [...], "weights_used": {...},
             "coverage": {per-feature missing %, group contributions},
             "n_days_rain": int}
    """
    frames: dict[str, pd.DataFrame] = {
        "terrain": terrain_features(grid, grid_obj),
        "rainfall": rainfall_features(grid),
    }
    covers: dict[str, dict] = {}
    for g in ("lulc", "soil", "geology"):
        if not GROUP_SCHEMA[g]["present"]:
            continue
        fr, cv = GROUP_SCHEMA[g]["builder"](grid, grid_obj)
        if not fr.empty:
            frames[g] = fr
            covers[g] = cv
            log.info("%s group: %d features (%d coverage cols)",
                     g, len(fr.columns) - len(COVERAGE_COLS.get(g, ())),
                     len(COVERAGE_COLS.get(g, ())))

    active = [g for g in GROUP_SCHEMA if g in frames]
    weights = _renormalise({g: GROUP_SCHEMA[g]["weight"] for g in active})
    feats = pd.concat([frames[g] for g in active], axis=1) \
                .reindex(grid["cell_id"].values)

    blocks: list[np.ndarray] = []
    group_vars: dict[str, float] = {}
    for g in active:
        spec_cols = GROUP_SCHEMA[g]["cols"]
        cols = ([c for c in feats.columns if c.startswith("geo_")]
                if spec_cols is None else
                [c for c in feats.columns if c in spec_cols])
        z = _zscore_cols(feats[cols].to_numpy(dtype=np.float64))
        blocks.append(z * weights[g])
        group_vars[g] = float(np.asarray(z, dtype=np.float64).var(axis=0).sum())
    W = np.hstack(blocks).astype(np.float32)
    total_var = max(sum(group_vars.values()), 1e-12)
    group_contrib = {g: v / total_var for g, v in group_vars.items()}

    missing: dict[str, float] = {}
    pct_missing: dict[str, dict] = {}
    for g in active:
        if g in covers and covers[g].get("pct_missing"):
            pct_missing[g] = covers[g]["pct_missing"]
        else:
            pct_missing[g] = {}
    for g in active:
        spec_cols = GROUP_SCHEMA[g]["cols"]
        cols = ([c for c in feats.columns if c.startswith("geo_")]
                if spec_cols is None else
                [c for c in feats.columns if c in spec_cols])
        for c in cols:
            missing[c] = float(np.isnan(feats[c].to_numpy()).mean() * 100)

    n_days = 0
    if "rain_days_used" in feats:
        n_days = int(feats["rain_days_used"].iloc[0])

    return {
        "features": feats,
        "W": W,
        "groups_active": active,
        "weights_used": weights,
        "group_variance_contribution": group_contrib,
        "coverage": {
            "per_group_mean": pct_missing,
            "per_feature_missing_pct": missing,
        },
        "n_days_rain": n_days,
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