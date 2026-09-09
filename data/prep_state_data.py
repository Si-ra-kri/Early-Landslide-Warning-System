"""
Full-coverage data preparation for the config-selected zoning state.

The cached NE India DEM/IMERG footprints stop at 96 deg E / 28 deg N, but
Arunachal Pradesh extends farther north and east.  This module fetches:

  1. NASADEM tiles covering the selected state (merged GeoTIFF in WGS84).
  2. IMERG-Daily (GPM_3IMERGDF) for the selected state bbox for all monsoon
     days in the configured TRAIN/VAL/TEST window, checkpointed per date so a
     partial run can resume.

Everything is cached under cache/ so the zoning pipeline runs offline after
the first full fetch.
"""
from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import rasterio
import rasterio.merge
import requests
from tqdm import tqdm

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    OPENTOPOGRAPHY_API_KEY, EARTHDATA_TOKEN,
    IMERG_BASE_URL, MONSOON_MONTHS, TRAIN_YEARS, VAL_YEAR, TEST_YEAR,
    CACHE_DEM, CACHE_DIR,
)

log = logging.getLogger(__name__)

STATE = "Arunachal Pradesh"
STATE_BBOX = {"west": 91.0, "south": 26.0, "east": 97.8, "north": 30.0}

# Small tiles (2 deg x 2 deg) download reliably and verify cleanly.  The full
# AP bbox is covered independently of the older NE India cache.
AP_DEM_TILES = [
    {"west": 91.0, "south": 26.0, "east": 93.0, "north": 28.0},
    {"west": 93.0, "south": 26.0, "east": 95.0, "north": 28.0},
    {"west": 95.0, "south": 26.0, "east": 97.0, "north": 28.0},
    {"west": 97.0, "south": 26.0, "east": 98.0, "north": 28.0},
    {"west": 91.0, "south": 28.0, "east": 93.0, "north": 30.0},
    {"west": 93.0, "south": 28.0, "east": 95.0, "north": 30.0},
    {"west": 95.0, "south": 28.0, "east": 97.0, "north": 30.0},
    {"west": 97.0, "south": 28.0, "east": 98.0, "north": 30.0},
]
AP_DEM_CACHE = CACHE_DEM / f"arunachal_native.tif"

AP_IMERG_DIR = CACHE_DIR / "imerg_daily_arunachal"
AP_IMERG_DIR.mkdir(parents=True, exist_ok=True)

# IMERG grid index lookup: lat = -89.95 + idx*0.1 ; lon = -179.95 + idx*0.1
IMERG_LAT_START = int(round((STATE_BBOX["south"] + 89.95) / 0.1))
IMERG_LAT_END   = int(round((STATE_BBOX["north"] + 89.95) / 0.1))
IMERG_LON_START = int(round((STATE_BBOX["west"]  + 179.95) / 0.1))
IMERG_LON_END   = int(round((STATE_BBOX["east"]  + 179.95) / 0.1))


# ─── NASADEM ────────────────────────────────────────────────────────────────

def _request_dem(west, south, east, north) -> bytes:
    if not OPENTOPOGRAPHY_API_KEY:
        raise EnvironmentError("OPENTOPOGRAPHY_API_KEY is not set.")
    params = {
        "demtype": "NASADEM", "west": west, "south": south,
        "east": east, "north": north, "outputFormat": "GTiff",
        "API_Key": OPENTOPOGRAPHY_API_KEY,
    }
    resp = requests.get(
        "https://portal.opentopography.org/API/globaldem",
        params=params, timeout=600,
    )
    resp.raise_for_status()
    return resp.content


def _verify_tile(path: Path) -> bool:
    """Best-effort integrity check: read a few scattered blocks."""
    try:
        import rasterio.windows as windows
        with rasterio.open(path) as ds:
            h, w = ds.height, ds.width
            for win in [
                windows.Window(0, 0, min(w, 512), min(h, 512)),
                windows.Window(max(w - 512, 0), max(h - 512, 0), 512, 512),
                windows.Window(w // 2, h // 2, 512, 512),
            ]:
                ds.read(1, window=win)
        return True
    except Exception as e:
        log.warning("  tile integrity failed: %s", e)
        return False


def fetch_state_dem(force: bool = False) -> Path:
    """Download + merge NASADEM tiles for the state into one GeoTIFF."""
    if AP_DEM_CACHE.exists() and not force:
        log.info(f"State DEM already cached: {AP_DEM_CACHE}")
        return AP_DEM_CACHE

    tile_paths = []
    for i, tile in enumerate(AP_DEM_TILES, 1):
        tp = CACHE_DEM / f"arunachal_tile_{i}.tif"
        ok = False
        for attempt in range(1, 4):
            if tp.exists() and not force and _verify_tile(tp):
                ok = True
                break
            tp.unlink(missing_ok=True)
            log.info(f"  Downloading NASADEM tile {i}/2 "
                     f"[{tile['south']}-{tile['north']}N, {tile['west']}-{tile['east']}E] "
                     f"(attempt {attempt}/3) ...")
            try:
                tp.write_bytes(_request_dem(**tile))
            except Exception as e:
                log.warning("  download error: %s", e)
                continue
            if _verify_tile(tp):
                ok = True
                break
        if not ok:
            raise RuntimeError(f"NASADEM tile {i}/2 failed verification after 3 attempts.")
        tile_paths.append(tp)

    datasets = [rasterio.open(p) for p in tile_paths]
    try:
        mosaic, transform = rasterio.merge.merge(datasets)
        profile = datasets[0].profile.copy()
        profile.update({"height": mosaic.shape[1], "width": mosaic.shape[2],
                        "transform": transform})
        with rasterio.open(AP_DEM_CACHE, "w", **profile) as dst:
            dst.write(mosaic)
    finally:
        for ds in datasets:
            ds.close()
    log.info(f"State DEM merged -> {AP_DEM_CACHE}")
    return AP_DEM_CACHE


# ─── IMERG ──────────────────────────────────────────────────────────────────

def _daily_url(date: datetime) -> str:
    ds = date.strftime("%Y%m%d")
    return (
        f"{IMERG_BASE_URL}/{date.strftime('%Y')}/{date.strftime('%m')}/"
        f"3B-DAY.MS.MRG.3IMERG.{ds}-S000000-E235959.V07B.nc4"
    )


def _constraint() -> str:
    t = "0:1:0"
    lo = f"{IMERG_LON_START}:1:{IMERG_LON_END}"
    la = f"{IMERG_LAT_START}:1:{IMERG_LAT_END}"
    return f"?precipitation[{t}][{lo}][{la}]"


def fetch_ap_imerg_day(date: datetime, force: bool = False) -> np.ndarray | None:
    """Fetch one day of IMERG for the state bbox -> [n_lat, n_lon] mm."""
    path = AP_IMERG_DIR / f"{date.strftime('%Y%m%d')}.npy"
    if path.exists() and not force:
        return np.load(path)
    if not EARTHDATA_TOKEN:
        raise EnvironmentError("EARTHDATA_TOKEN is not set.")

    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {EARTHDATA_TOKEN}"})
    url = _daily_url(date)
    ce = _constraint()
    n_lon = IMERG_LON_END - IMERG_LON_START + 1
    n_lat = IMERG_LAT_END - IMERG_LAT_START + 1

    data = None
    for attempt in range(3):
        try:
            from pydap.client import open_url as pydap_open
            ds = pydap_open(url + ce, session=s, output_grid=False)
            raw = np.asarray(ds["precipitation"][0])
            if raw.ndim == 3:
                raw = raw[0]
            data = np.where(raw < 0, 0.0, raw).T.astype(np.float32)
            break
        except Exception as e:
            log.warning("  attempt %s/3 failed %s: %s", attempt + 1, date.date(), e)
            time.sleep(2 ** attempt)

    if data is None:
        from data.imerg_fetcher import _parse_ascii_grid
        try:
            resp = s.get(url + ".ascii" + ce, timeout=180)
            resp.raise_for_status()
            raw = _parse_ascii_grid(resp.text, n_lat, n_lon, IMERG_LON_START)
            data = np.where(raw < 0, 0.0, raw).T.astype(np.float32)
        except Exception as e:
            log.error("IMERG retrieval failed for %s: %s", date.date(), e)
            return None

    if data.shape != (n_lat, n_lon):
        log.error("shape mismatch %s for %s", data.shape, date.date())
        return None
    np.save(path, data)
    return data


def fetch_state_imerg(force: bool = False) -> int:
    """Fetch all monsoon days in the configured years for the state bbox."""
    years = sorted(set(TRAIN_YEARS + [VAL_YEAR, TEST_YEAR]))
    dates = []
    cur = datetime(years[0], 1, 1)
    end = datetime(years[-1], 12, 31)
    while cur <= end:
        if cur.month in MONSOON_MONTHS:
            dates.append(cur)
        cur += timedelta(days=1)

    n_done = sum(1 for d in dates if (AP_IMERG_DIR / f"{d.strftime('%Y%m%d')}.npy").exists())
    log.info(f"IMERG state fetch: {len(dates)} monsoon days "
             f"({years[0]}-{years[-1]}), {n_done} already cached")

    failures = 0
    for date in tqdm(dates, desc="IMERG (state bbox)", unit="day"):
        if not force and (AP_IMERG_DIR / f"{date.strftime('%Y%m%d')}.npy").exists():
            continue
        if fetch_ap_imerg_day(date) is None:
            failures += 1
    log.info(f"IMERG state fetch complete — {len(dates) - failures} days OK, {failures} failed")
    return failures


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(levelname)s %(message)s")
    import sys as _sys
    task = _sys.argv[1] if len(_sys.argv) > 1 else "all"
    log.info("=== Preparing full-coverage data for %s (task=%s) ===", STATE, task)
    if task in ("all", "dem"):
        fetch_state_dem()
    if task in ("all", "imerg"):
        fetch_state_imerg()
    log.info("=== Data prep done ===")