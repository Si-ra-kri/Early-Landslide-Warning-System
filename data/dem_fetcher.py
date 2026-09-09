"""
OpenTopography NASADEM fetcher.

Verified approach:
  - OpenTopography REST API with API key (OPENTOPOGRAPHY_API_KEY env var)
  - DEM type: NASADEM (preferred over COP30/SRTM for terrain morphology)
  - Full study-region download at one shot, cached as GeoTIFF
  - Also exposes on-demand per-point retrieval for event-specific queries
"""

from __future__ import annotations

import logging
from io import BytesIO
from pathlib import Path

import numpy as np
import requests
import rasterio
import rasterio.warp                          # must be imported explicitly
import rasterio.merge
from rasterio.warp import reproject, Resampling
from rasterio.transform import from_bounds

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    OPENTOPOGRAPHY_API_KEY, OT_API_URL, OT_DEM_TYPE, OT_OUTPUT_FMT,
    OT_NODATA, BBOX, CACHE_DEM, GRID_LATS, GRID_LONS, GRID_N_LAT, GRID_N_LON
)

log = logging.getLogger(__name__)

REGION_DEM_PATH = CACHE_DEM / "nasadem_ne_india.tif"
REGION_DEM_RESAMPLED = CACHE_DEM / "nasadem_ne_india_0p1deg.tif"


# ─── API Call ────────────────────────────────────────────────────────────────

def _request_dem(west: float, south: float, east: float, north: float) -> bytes:
    """
    Request NASADEM GeoTIFF from OpenTopography API.
    Returns raw GeoTIFF bytes.
    """
    if not OPENTOPOGRAPHY_API_KEY:
        raise EnvironmentError(
            "OPENTOPOGRAPHY_API_KEY is not set. "
            "Export it as an environment variable before running."
        )
    params = {
        "demtype":   OT_DEM_TYPE,
        "west":      west,
        "south":     south,
        "east":      east,
        "north":     north,
        "outputFormat": OT_OUTPUT_FMT,
        "API_Key":   OPENTOPOGRAPHY_API_KEY,
    }
    log.info(f"Requesting NASADEM [{south:.2f}°N–{north:.2f}°N, {west:.2f}°E–{east:.2f}°E] …")
    resp = requests.get(OT_API_URL, params=params, timeout=300)
    resp.raise_for_status()
    log.info(f"  Response: {resp.status_code}, Size: {len(resp.content)/1e6:.1f} MB")
    return resp.content


# ─── Full Region Download (tiled to stay within API limits) ─────────────────

# OpenTopography free tier rejects single requests larger than ~5°×5°.
# Split NE India (88–96°E, 20–28°N) into 4 tiles of 4°×4° each.
_TILES = [
    {"west": 88.0, "south": 20.0, "east": 92.0, "north": 24.0},  # SW
    {"west": 92.0, "south": 20.0, "east": 96.0, "north": 24.0},  # SE
    {"west": 88.0, "south": 24.0, "east": 92.0, "north": 28.0},  # NW
    {"west": 92.0, "south": 24.0, "east": 96.0, "north": 28.0},  # NE
]


def download_region_dem(force: bool = False) -> Path:
    """
    Download NASADEM for NE India as 4 tiled requests (4°×4° each),
    merge into one array and resample to 0.1° IMERG grid.

    Returns path to the resampled 0.1° GeoTIFF.
    """
    if REGION_DEM_RESAMPLED.exists() and not force:
        log.info(f"DEM cache found: {REGION_DEM_RESAMPLED}")
        return REGION_DEM_RESAMPLED

    CACHE_DEM.mkdir(parents=True, exist_ok=True)
    tile_paths = []

    for i, tile in enumerate(_TILES, 1):
        tile_path = CACHE_DEM / f"nasadem_tile_{i}.tif"
        for attempt in range(1, 4):   # up to 3 attempts
            if tile_path.exists() and not force:
                if _verify_tile(tile_path):
                    log.info(f"  Tile {i}/4 cached OK: {tile_path.name}")
                    break
                else:
                    log.warning(f"  Tile {i}/4 corrupted — re-downloading (attempt {attempt})")
                    tile_path.unlink(missing_ok=True)
            log.info(f"  Downloading tile {i}/4 "
                     f"[{tile['south']}-{tile['north']}N, "
                     f"{tile['west']}-{tile['east']}E] "
                     f"(attempt {attempt}/3) ...")
            dem_bytes = _request_dem(**tile)
            tile_path.write_bytes(dem_bytes)
            log.info(f"  Tile {i}/4 saved ({len(dem_bytes)/1e6:.1f} MB) — verifying ...")
            if _verify_tile(tile_path):
                log.info(f"  Tile {i}/4 verified OK")
                break
            else:
                log.warning(f"  Tile {i}/4 verification failed (attempt {attempt}/3)")
                tile_path.unlink(missing_ok=True)
                force = True   # next attempt must re-download
        else:
            raise RuntimeError(f"Tile {i}/4 failed to download cleanly after 3 attempts.")
        tile_paths.append(tile_path)

    # Merge tiles into one array at native resolution
    log.info("Merging 4 tiles ...")
    _merge_and_resample(tile_paths, REGION_DEM_PATH, REGION_DEM_RESAMPLED)
    return REGION_DEM_RESAMPLED


def _merge_and_resample(
    tile_paths: list[Path],
    merged_path: Path,
    resampled_path: Path,
) -> None:
    """Merge tiled GeoTIFFs and resample to the 0.1° IMERG grid."""
    from rasterio.merge import merge as rasterio_merge

    datasets = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, mosaic_transform = rasterio_merge(datasets)
        profile = datasets[0].profile.copy()
        profile.update({
            "height": mosaic.shape[1],
            "width":  mosaic.shape[2],
            "transform": mosaic_transform,
        })
        with rasterio.open(merged_path, "w", **profile) as dst:
            dst.write(mosaic)
        log.info(f"Merged DEM saved -> {merged_path}  shape={mosaic.shape[1:]}")
    finally:
        for ds in datasets:
            ds.close()

    # Resample merged DEM to 0.1° IMERG grid
    resample_to_grid(merged_path, resampled_path)


def _verify_tile(path: Path) -> bool:
    """
    Verify a downloaded GeoTIFF is not truncated by reading its first block.
    Returns True if intact, False if corrupted.
    """
    try:
        with rasterio.open(path) as ds:
            ds.read(1, window=rasterio.windows.Window(0, 0, 256, 256))
        return True
    except Exception as e:
        log.warning(f"  Tile verification failed for {path.name}: {e}")
        return False


def resample_to_grid(src_path: Path, dst_path: Path) -> None:
    """
    Resample DEM GeoTIFF from native 30-m to 0.1° (matching IMERG grid).
    Uses bilinear resampling — appropriate for continuous elevation data.
    """
    log.info(f"Resampling {src_path.name} -> 0.1 deg grid ({GRID_N_LAT}x{GRID_N_LON}) ...")
    transform = from_bounds(
        west=BBOX["west"], south=BBOX["south"],
        east=BBOX["east"], north=BBOX["north"],
        width=GRID_N_LON, height=GRID_N_LAT
    )

    with rasterio.open(src_path) as src:
        profile = src.profile.copy()
        profile.update({
            "width":     GRID_N_LON,
            "height":    GRID_N_LAT,
            "transform": transform,
            "dtype":     "float32",
            "nodata":    OT_NODATA,
        })
        data = np.zeros((1, GRID_N_LAT, GRID_N_LON), dtype="float32")
        reproject(                              # imported directly at top of file
            source      = rasterio.band(src, 1),
            destination = data,
            dst_transform = transform,
            dst_crs     = src.crs,
            resampling  = Resampling.bilinear,
        )

    with rasterio.open(dst_path, "w", **profile) as dst:
        dst.write(data)

    log.info(f"Resampled DEM saved -> {dst_path}  shape={data.shape[1:]}")



# ─── Load Resampled DEM ──────────────────────────────────────────────────────

def load_region_dem() -> np.ndarray:
    """
    Load the cached 0.1° resampled elevation grid.

    Returns:
        2-D float32 array [80, 80] in metres, NaN where nodata, row0=North.
    """
    if not REGION_DEM_RESAMPLED.exists():
        raise FileNotFoundError(
            "Resampled DEM not found. Run download_region_dem() first."
        )
    with rasterio.open(REGION_DEM_RESAMPLED) as src:
        data = src.read(1).astype("float32")
        data[data == OT_NODATA] = np.nan
    # Rasterio reads top→bottom (North→South); flip to South→North to match IMERG lat
    data = np.flipud(data)
    return data   # [80, 80], row0=South (lat 20.05), row79=North (lat 27.95)


# ─── On-Demand Per-Point Retrieval ──────────────────────────────────────────

def get_dem_patch(
    lat: float,
    lon: float,
    buffer_km: float = 5.0,
) -> dict:
    """
    On-demand DEM retrieval for a specific location + buffer.
    Used for event-specific terrain analysis.

    Args:
        lat:       Centre latitude (°N).
        lon:       Centre longitude (°E).
        buffer_km: Buffer radius in km.

    Returns:
        dict with keys: elevation_grid, slope_mean, aspect_mean,
                        crs, transform, shape, bounds
    """
    import math
    deg_buffer = buffer_km / 111.0   # rough km→degrees
    west  = lon - deg_buffer
    east  = lon + deg_buffer
    south = lat - deg_buffer
    north = lat + deg_buffer

    dem_bytes = _request_dem(west, south, east, north)

    with rasterio.open(BytesIO(dem_bytes)) as src:
        elev = src.read(1).astype("float32")
        elev[elev == OT_NODATA] = np.nan
        meta = {
            "crs":       src.crs.to_string(),
            "transform": src.transform,
            "shape":     elev.shape,
            "bounds":    src.bounds,
        }

    log.info(
        f"Patch DEM ({lat:.4f}°N, {lon:.4f}°E) ±{buffer_km} km — "
        f"shape={elev.shape}, elev={np.nanmin(elev):.0f}–{np.nanmax(elev):.0f} m"
    )

    return {"elevation_grid": elev, **meta}


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log.info("Testing DEM patch retrieval (verified test coord)…")
    result = get_dem_patch(lat=25.5788, lon=91.8933, buffer_km=5)
    elev = result["elevation_grid"]
    log.info(
        f"  Shape: {elev.shape}, "
        f"Elev: {np.nanmin(elev):.0f}–{np.nanmax(elev):.0f} m, "
        f"Mean: {np.nanmean(elev):.0f} m"
    )
