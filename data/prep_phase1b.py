"""
Phase 1B environmental data preparation (beyond terrain + rainfall).

Builds three additional feature sources for the 1 km zoning grid, each cached
in its NATIVE resolution (no fake 1-km downscaling — aggregation into the
existing 1 km lattice happens later in zones/feature_aggregation.py):

  LULC   ESA WorldCover v200 (2021), 10 m discrete classification
         (public AWS S3, streamed + window-clipped)  -> cache/lulc/worldcover_ap_wgs84.tif
  SOIL   ISRIC SoilGrids 2.0, 250 m (clay, sand, silt, bdod, soc, phh2o),
         depth-averaged 0-30 cm               -> cache/soil/<prop>_0-30cm_utm.tif
  GEO    GLiM Global Lithological Map v1.0, gridded 0.5 deg (PANGAEA
         DOI 10.1594/PANGAEA.788537)         -> cache/geology/glim_ap_wgs84.tif

Usage:
    python data/prep_phase1b.py geology     # GLiM (local, near-instant)
    python data/prep_phase1b.py soil        # SoilGrids (remote window reads)
    python data/prep_phase1b.py lulc        # WorldCover clip (S3 range reads)

The state bbox is taken from the real analysis grid (Grid1km), so the extent
always matches the existing 1-km cells.
"""
from __future__ import annotations

import json
import logging
import math
import os
import sys
from pathlib import Path

import numpy as np
import rasterio
from rasterio import Affine, warp
from rasterio.enums import Resampling
from rasterio.transform import from_bounds
from rasterio.windows import from_bounds as window_from_bounds

import sys
sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
import config
from config import (
    CACHE_DIR, STATE_PROJ_CRS, GRID_SIZE_METERS,
    GEOLOGY_RASTER_PATH, GEOLOGY_CLASS_LEGEND, LULC_RASTER_PATH,
    WORLDCOVER_BASE, WORLDCOVER_TILES,
    SOIL_DIR, SOIL_PROPERTIES, SOIL_DEPTHS, SOIL_DEPTH_WEIGHTS,
)

log = logging.getLogger("prep_phase1b")

ICH_PROJ = "+proj=igh +datum=WGS84 +no_defs +units=m +towgs84=0,0,0"
SOIL_VRT = "https://files.isric.org/soilgrids/latest/data/{prop}/{prop}_{depth}_mean.vrt"
GLIM_ZIP = CACHE_DIR / "geology" / "glim_pangaea.zip"
GLIM_ASC = CACHE_DIR / "geology" / "glim_wgs84_0point5deg.txt.asc"

GLIM_NAMES = {  # GLiM v1.0 16 level-1 lithology classes (Hartmann & Moosdorf 2012)
    1: "unconsolidated sediments", 2: "basic volcanic", 3: "mixed sedimentary",
    4: "basic plutonic", 5: "mixed sedimentary-volcanic", 6: "carbonate sedimentary",
    7: "acid volcanic", 8: "metamorphic", 9: "acid plutonic", 10: "intermediate volcanic",
    11: "water body", 12: "pyroclastic", 13: "intermediate plutonic", 14: "evaporite",
    15: "no data", 16: "ice / glacier",
}

# buffer around the grid bbox (in the source CRS units) for clipping windows
GEO_MARGIN_DEG = 0.5
LULC_MARGIN_DEG = 0.01
SOIL_MARGIN_M = 2500.0
SOIL_DST_RES = 250.0


def _read_grid_bounds():
    """(w, s, e, n) bounding box in EPSG:4326 of the full lattice + Grid1km."""
    from zones.state_boundaries import load_state_boundary
    from zones.grid_1km import Grid1km
    import geopandas as gpd
    from shapely.geometry import box
    b = load_state_boundary()
    g = Grid1km(b)
    s = float(GRID_SIZE_METERS)
    xmin, ymin = g.x0, g.y0
    xmax = g.x0 + g.ncols * s
    ymax = g.y0 + g.nrows * s
    gdf = gpd.GeoSeries(box(xmin, ymin, xmax, ymax), crs=g.crs).to_crs("EPSG:4326")
    return gdf.total_bounds, g


# ─── GEOLOGY (GLiM, 0.5 deg gridded) ─────────────────────────────────────────

def prepare_geology() -> Path:
    bounds, g = _read_grid_bounds()
    w, s, e, n = bounds
    win_w = max(GEO_MARGIN_DEG, (e - w) / 10)
    win_s = max(GEO_MARGIN_DEG, (n - s) / 10)
    wbox, sbox, ebox, nbox = w - win_w, s - win_s, e + win_w, n + win_s

    if not GEOLOGY_RASTER_PATH.exists():
        if not GLIM_ZIP.exists():
            raise FileNotFoundError(
                f"{GLIM_ZIP} missing — download from PANGAEA DOI 10.1594/PANGAEA.788537 "
                "(https://hdl.handle.net/10013/epic.39939.d001) into cache/geology/")
        with zipfile.ZipFile(GLIM_ZIP) as z:
            z.extract("glim_wgs84_0point5deg.txt.asc", GLIM_ASC.parent)
    asc = str(GLIM_ASC)

    try:
        ds = rasterio.open(asc)
    except rasterio.errors.RasterioIOError:
        ds = rasterio.open(asc, driver="AAIGrid")
    try:
        win = window_from_bounds(wbox, sbox, ebox, nbox, ds.transform)
        arr = ds.read(1, window=win).astype(np.int16)
        tr = ds.window_transform(win)
        prof = dict(driver="GTiff", dtype="int16", width=arr.shape[1],
                    height=arr.shape[0], count=1, crs="EPSG:4326",
                    transform=tr, nodata=-9999)
        GEOLOGY_RASTER_PATH.parent.mkdir(parents=True, exist_ok=True)
        with rasterio.open(GEOLOGY_RASTER_PATH, "w", **prof) as out:
            out.write(arr, 1)
    finally:
        ds.close()

    # class legend
    legend = {}
    with zipfile.ZipFile(GLIM_ZIP) as z:
        cls_txt = z.read("Classnames.txt").decode("utf-8-sig")
    for line in cls_txt.splitlines()[1:]:
        parts = [p.strip().strip('"') for p in line.split(";")]
        if len(parts) >= 4:
            try:
                code = int(parts[1])
            except ValueError:
                continue
            legend[str(code)] = {
                "code": parts[3],
                "name": GLIM_NAMES.get(code, f"class {code}"),
            }
    GEOLOGY_CLASS_LEGEND.parent.mkdir(parents=True, exist_ok=True)
    GEOLOGY_CLASS_LEGEND.write_text(json.dumps(legend, indent=1), encoding="utf-8")
    log.info("GLiM prepared -> %s (classes in AP legend at %s)",
             GEOLOGY_RASTER_PATH, GEOLOGY_CLASS_LEGEND)
    return GEOLOGY_RASTER_PATH


# ─── SOIL (ISRIC SoilGrids 2.0, 250 m, IGH native) ───────────────────────────

def _igh_bounds(w, s, e, n):
    from pyproj import Transformer
    tr = Transformer.from_crs("EPSG:4326", ICH_PROJ, always_xy=True)
    xs = [w, e, e, w]
    ys = [n, n, s, s]
    X, Y = tr.transform(xs, ys)
    return min(X), min(Y), max(X), max(Y)


def prepare_soil() -> list[Path]:
    bounds, g = _read_grid_bounds()
    w, s, e, n = bounds
    xmin, ymin, xmax, ymax = _igh_bounds(w, s, e, n)
    x0, y0 = xmin - SOIL_MARGIN_M, ymin - SOIL_MARGIN_M
    x1, y1 = xmax + SOIL_MARGIN_M, ymax + SOIL_MARGIN_M

    # destination: metric 250 m grid in the state projected CRS
    dst_w = SOIL_DST_RES
    dstx0 = np.floor(g.x0 / dst_w) * dst_w
    dsty0 = np.floor(g.y0 / dst_w) * dst_w
    dsty1 = dsty0 + float(GRID_SIZE_METERS * g.nrows)
    dstx1 = dstx0 + float(GRID_SIZE_METERS * g.ncols)
    nw = int(np.ceil((dstx1 - dstx0) / dst_w))
    nh = int(np.ceil((dsty1 - dsty0) / dst_w))
    dst_tr = Affine(dst_w, 0, dstx0, 0, -dst_w, dsty1)

    out_files = []
    SOIL_DIR.mkdir(parents=True, exist_ok=True)
    for prop in SOIL_PROPERTIES:
        depth_maps = []
        for depth in SOIL_DEPTHS:
            dst_path = SOIL_DIR / f"{prop}_{depth}.tif"
            if not dst_path.exists():
                url = SOIL_VRT.format(prop=prop, depth=depth)
                arr, prof = _warp_window(url, x0, y0, x1, y1, dst_tr, (nh, nw), STATE_PROJ_CRS)
                prof.update(driver="GTiff", dtype="float32", nodata=np.nan)
                with rasterio.open(dst_path, "w", **prof) as out:
                    out.write(arr.astype(np.float32), 1)
            with rasterio.open(dst_path) as d:
                depth_maps.append(d.read(1))
            log.info("soil %s %s: %s", prop, depth, dst_path)
        # depth-weighted 0–30 cm mean (masks NoData per layer)
        wts = np.asarray(SOIL_DEPTH_WEIGHTS, dtype=np.float32) / sum(SOIL_DEPTH_WEIGHTS)
        ws = [d * w for d, w in zip(depth_maps, wts)]
        valid = [np.isfinite(d) for d in depth_maps]
        wsum = np.full_like(depth_maps[0], np.nan, dtype=np.float32)
        denom = np.sum([v * wt for v, wt in zip(valid, wts)], axis=0)
        num = np.zeros_like(depth_maps[0], dtype=np.float32)
        for wd, v in zip(ws, valid):
            num = np.where(v, num + wd, num)
        wsum = np.where(denom > 0, num / np.maximum(denom, 1e-12), np.nan)
        agg_path = SOIL_DIR / f"{prop}_0-30cm_utm.tif"
        with rasterio.open(dst_path) as ref:
            prof = dict(driver="GTiff", dtype="float32", width=nw, height=nh, count=1,
                        crs=STATE_PROJ_CRS, transform=dst_tr, nodata=np.nan)
        with rasterio.open(agg_path, "w", **prof) as out:
            out.write(wsum.astype(np.float32), 1)
        valid_frac = float(np.isfinite(wsum).mean())
        rng = np.nanpercentile(wsum, [1, 99])
        log.info("soil 0-30cm %s: valid %.1f%%  p1..p99 %.3f..%.3f",
                 prop, 100 * valid_frac, rng[0], rng[1])
        out_files.append(agg_path)
    return out_files


def _warp_window(url, x0, y0, x1, y1, dst_tr, dst_shape, dst_crs):
    import numpy as np
    with rasterio.open(url) as ds:
        win = window_from_bounds(x0, y0, x1, y1, ds.transform)
        src_arr = ds.read(1, window=win, masked=True).astype(np.float32)
        src_tr = ds.window_transform(win)
        dst = np.full(dst_shape, np.nan, dtype=np.float64)
        warp.reproject(
            source=src_arr.filled(np.nan),
            src_crs=ds.crs,
            src_transform=src_tr,
            src_nodata=np.nan,
            destination=dst,
            dst_crs=dst_crs,
            dst_transform=dst_tr,
            dst_nodata=np.nan,
            resampling=Resampling.nearest,
        )
        prof = dict(crs=dst_crs, transform=dst_tr, dtype="float32",
                    width=dst.shape[1], height=dst.shape[0], count=1)
        return dst, prof


# ─── LULC (ESA WorldCover v200, 10 m, streamed S3 → windowed clip) ──────────

_READ_BAND_PX = 4096       # cap on rows per remote window read (memory bound)

def prepare_lulc() -> Path | None:
    """Clip the public ESA WorldCover v200 (2021) COG tiles to the state bbox.

    Each 3 deg tile is window-read as a Range request from S3 and written into
    the native 10 m (WGS84) clip in `cache/lulc/` — the global rasters are
    never downloaded.  Tiles share one global 10 m pixel grid, so the clip is
    a straight mosaic (no resampling, no interpolation).
    """
    if LULC_RASTER_PATH.exists():
        log.info("LULC clip exists: %s", LULC_RASTER_PATH)
        return LULC_RASTER_PATH

    bounds, _ = _read_grid_bounds()
    w, s, e, n = bounds
    wbox, sbox, ebox, nbox = w - LULC_MARGIN_DEG, s - LULC_MARGIN_DEG, \
                             e + LULC_MARGIN_DEG, n + LULC_MARGIN_DEG
    LULC_RASTER_PATH.parent.mkdir(parents=True, exist_ok=True)

    parts = []                      # (url, col_off, row_off, ncols, nrows) in sheet px
    px = None
    anchor_col = anchor_row = None
    for tile in WORLDCOVER_TILES:
        url = f"{WORLDCOVER_BASE}ESA_WorldCover_10m_2021_v200_{tile}_Map.tif"
        try:
            ds = rasterio.open(url)
        except Exception as ex:
            log.warning("  tile %s open failed: %r (skipped)", tile, ex)
            continue
        with ds:
            if px is None:
                px = abs(ds.transform.a)
            tw, ts, te, tn = ds.bounds                 # tile WGS84 extent
            # clamped window inside the tile, snapped to its pixel grid
            c0 = max(0, int((max(wbox, tw) - ds.transform.c) // px))
            c1 = min(ds.width, int(math.ceil((min(ebox, te) - ds.transform.c) / px)))
            r0 = max(0, int((ds.transform.f - min(nbox, tn)) // px))
            r1 = min(ds.height, int(math.ceil((ds.transform.f - max(sbox, ts)) / px)))
            if c1 <= c0 or r1 <= r0:
                log.warning("  tile %s: no overlap with bbox", tile)
                continue
            col_world = round(ds.transform.c / px) + c0     # global col of window
            row_world = round((90.0 - ds.transform.f) / px) + r0  # global row
        if anchor_col is None:
            anchor_col, anchor_row = col_world, row_world
        else:
            anchor_col = min(anchor_col, col_world)
            anchor_row = min(anchor_row, row_world)
        parts.append((url, col_world, row_world, c0, r0, c1 - c0, r1 - r0))
        log.info("  tile %s: window %dx%d, world origin (%d, %d)",
                 tile, c1 - c0, r1 - r0, col_world, row_world)

    if not parts:
        raise RuntimeError("WorldCover clip failed — no tile overlapped the bbox")

    sheet_w = max((p[1] - anchor_col) + p[5] for p in parts)
    sheet_h = max((p[2] - anchor_row) + p[6] for p in parts)
    out_tr = Affine(px, 0, anchor_col * px, 0, -px, 90.0 - anchor_row * px)
    prof = dict(driver="GTiff", dtype="uint8", width=sheet_w, height=sheet_h,
                count=1, crs="EPSG:4326", transform=out_tr, nodata=255,
                tiled=True, blockxsize=256, blockysize=256, compress="lzw")
    tmp = LULC_RASTER_PATH.with_name("worldcover_ap_wgs84.tif.tmp")
    tmp.unlink(missing_ok=True)
    with rasterio.open(tmp, "w", **prof) as out:
        for url, col_world, row_world, c0, r0, nw, nh in parts:
            off_col = col_world - anchor_col
            off_row = row_world - anchor_row
            with rasterio.open(url) as ds:
                for y in range(0, nh, _READ_BAND_PX):
                    hb = min(_READ_BAND_PX, nh - y)
                    sub = rasterio.windows.Window(c0, r0 + y, nw, hb)
                    arr = ds.read(1, window=sub)
                    out.write(arr, 1, window=rasterio.windows.Window(
                        off_col, off_row + y, nw, hb))
            log.info("  mosaic: %s -> %dx%d at (%d, %d)",
                     url.rsplit("/", 1)[-1], nw, nh, off_col, off_row)
    os.replace(tmp, LULC_RASTER_PATH)

    with rasterio.open(LULC_RASTER_PATH) as ref:
        classes = np.zeros(101, dtype=np.int64)
        for y in range(0, ref.height, _READ_BAND_PX):
            hb = min(_READ_BAND_PX, ref.height - y)
            arr = ref.read(1, window=rasterio.windows.Window(0, y, ref.width, hb))
            classes += np.bincount(arr.ravel(), minlength=101)[:101]
        log.info("WorldCover clip -> %s (%d x %d px, classes %s)",
                 LULC_RASTER_PATH, ref.width, ref.height,
                 [(int(c), int(v)) for c, v in enumerate(classes) if v > 0])
        log.info("  cover classes: forest %s shrub %s grass %s crop %s built %s "
                 "bare %s water %s wetland %s mangrove %s",
                 *(int(classes[c]) for c in (10, 20, 30, 40, 50, 60, 80, 90, 95)))
    return LULC_RASTER_PATH


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    task = sys.argv[1] if len(sys.argv) > 1 else "all"
    if task in ("geology", "all"):
        prepare_geology()
    if task in ("soil", "all"):
        prepare_soil()
    if task in ("lulc", "all"):
        prepare_lulc()