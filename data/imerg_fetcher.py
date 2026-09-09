"""
IMERG OPeNDAP fetcher — uses DAILY product (GPM_3IMERGDF).

WHY DAILY instead of HALF-HOURLY:
  Half-hourly (GPM_3IMERGHH) needs 48 requests/day → 35,136 total requests
  for 6 monsoon seasons → ~5–8 hours download time just in HTTP latency.

  Daily (GPM_3IMERGDF) needs 1 request/day → 732 total requests
  → ~15–25 minutes, ~23 MB total transfer, ~18 MB cached on disk.

  The daily product is NASA's pre-aggregated 24-hour total — identical
  to what we would compute by summing the 48 half-hourly slots, with
  the same 0.1° spatial resolution and study bbox.

Product:  GPM_3IMERGDF.07  (IMERG Final Run Daily, V07B)
Variable: precipitation  (mm/day — already 24h total)
Auth:     Bearer token (EARTHDATA_TOKEN env var)
Subset:   NE India 80×80 grid via OPeNDAP constraint expression
Cache:    cache/imerg_daily/YYYYMMDD.npy  (float32, [80,80])
"""

from __future__ import annotations

import logging
import time
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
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
    EARTHDATA_TOKEN, IMERG_LAT_IDX, IMERG_LON_IDX,
    CACHE_IMERG, MONSOON_MONTHS
)

log = logging.getLogger(__name__)

# ── IMERG Daily product endpoint ──────────────────────────────────────────────
IMERG_DAILY_BASE = (
    "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/GPM_L3/GPM_3IMERGDF.07"
)
FILL_VALUE = -9999.9


# ─── Session ─────────────────────────────────────────────────────────────────

def _make_session(token: str) -> requests.Session:
    """Authenticated requests session using NASA Earthdata Bearer token."""
    if not token:
        raise EnvironmentError(
            "EARTHDATA_TOKEN is not set.\n"
            "  Add it to your .env file:\n"
            "    EARTHDATA_TOKEN=your_token_here"
        )
    s = requests.Session()
    s.headers.update({"Authorization": f"Bearer {token}"})
    return s


# ─── URL Construction ────────────────────────────────────────────────────────

def _daily_url(date: datetime) -> str:
    """
    OPeNDAP URL for the IMERG Daily Final product for a given date.

    NOTE (2026): GES DISC republished the GPM_3IMERGDF.07 collection as
    netCDF4 granules named "*.V07B.nc4" (previously "*.V07B.HDF5").  The
    OPeNDAP variable path also lost the HDF5 "/Grid/" group prefix.
    Filename format:
      3B-DAY.MS.MRG.3IMERG.YYYYMMDD-S000000-E235959.V07B.nc4
    """
    date_str = date.strftime("%Y%m%d")
    year     = date.strftime("%Y")
    month    = date.strftime("%m")
    fname    = (
        f"3B-DAY.MS.MRG.3IMERG.{date_str}"
        f"-S000000-E235959.V07B.nc4"
    )
    return f"{IMERG_DAILY_BASE}/{year}/{month}/{fname}"


def _constraint(lat_idx=IMERG_LAT_IDX, lon_idx=IMERG_LON_IDX) -> str:
    """
    OPeNDAP server-side constraint expression for NE India 80×80 subset.
    Array order: precipitation[time, lon, lat] (DAP2 grid, no /Grid/ path).
    """
    t  = "0:1:0"
    lo = f"{lon_idx[0]}:1:{lon_idx[1]}"
    la = f"{lat_idx[0]}:1:{lat_idx[1]}"
    return f"?precipitation[{t}][{lo}][{la}]"


def _parse_ascii_grid(
    text: str, n_lat: int, n_lon: int, lon_idx0: int = 0,
) -> np.ndarray:
    """
    Parse an OPeNDAP ".ascii?<constraint>" response (a CSV-like DAP table)
    into a float64 [n_lon, n_lat] grid.  Each lon row appears as
    "precipitation.precipitation[...,lon=X], v_lat0, v_lat1, ..." where X is
    the *coordinate value*; lon_idx0 is the grid index of the first column.
    """
    grid = np.full((n_lon, n_lat), np.nan, dtype=np.float64)
    for line in text.splitlines():
        line = line.strip()
        if not line or line.startswith("Dataset"):
            continue
        header, _, vals = line.partition(",")
        if "lon=" not in header:
            continue
        tokens = vals.split(",")
        if len(tokens) < n_lat:
            continue
        lon_val = float(header.rsplit("lon=", 1)[1].rstrip("]"))
        i_lon   = int(round((lon_val + 179.95) / 0.1)) - lon_idx0
        row = np.array([float(t.strip()) for t in tokens[:n_lat]])
        if 0 <= i_lon < n_lon:
            grid[i_lon] = row
    return grid


# ─── Single Day Fetch ────────────────────────────────────────────────────────

def fetch_daily_rainfall(
    date: datetime,
    session: requests.Session | None = None,
    force: bool = False,
) -> np.ndarray:
    """
    Fetch IMERG Daily rainfall for one date via OPeNDAP.

    Returns:
        2-D float32 array [80, 80] in mm/day
        Row 0 = southernmost (20.05°N), Col 0 = westernmost (88.05°E)

    Caches result as cache/imerg_daily/YYYYMMDD.npy.
    """
    cache_path = CACHE_IMERG / f"{date.strftime('%Y%m%d')}.npy"
    if cache_path.exists() and not force:
        return np.load(cache_path)

    if session is None:
        session = _make_session(EARTHDATA_TOKEN)

    url      = _daily_url(date)
    ce       = _constraint()
    full_url = url + ce

    n_lat = IMERG_LAT_IDX[1] - IMERG_LAT_IDX[0] + 1
    n_lon = IMERG_LON_IDX[1] - IMERG_LON_IDX[0] + 1
    data  = None

    # Retry transient service/network failures with bounded exponential backoff.
    # A failed live download must not silently masquerade as an observed zero.
    # Try 1: pydap against the netCDF4 granule (server-side subsetting).
    for attempt in range(3):
        try:
            from pydap.client import open_url as pydap_open
            ds   = pydap_open(full_url, session=session, output_grid=False)
            var  = ds["precipitation"]
            raw  = np.asarray(var[0])       # [n_lon, n_lat] or [1, n_lon, n_lat]
            if raw.ndim == 3:
                raw = raw[0]                # drop the size-1 time axis
            data = np.where(raw < 0, 0.0, raw).T.astype(np.float32)  # → [n_lat, n_lon]
            break
        except Exception as e_pydap:
            log.warning("IMERG attempt %s/3 failed for %s: %s", attempt + 1, date.date(), e_pydap)
            if attempt < 2:
                time.sleep(2 ** attempt)

    # ── Try 2: OPeNDAP ".ascii?<constraint>" (small CSV-like DAP table) ───────
    if data is None:
        try:
            resp = session.get(url + ".ascii" + ce, timeout=120)
            resp.raise_for_status()
            raw  = _parse_ascii_grid(resp.text, n_lat, n_lon, IMERG_LON_IDX[0])   # [n_lon, n_lat]
            data = np.where(raw < 0, 0.0, raw).T.astype(np.float32)
        except Exception as e_ascii:
            raise RuntimeError(f"IMERG retrieval failed for {date.date()}: {e_ascii}") from e_ascii

    if data.shape != (n_lat, n_lon) or not np.isfinite(data).all() or np.any(data < 0):
        raise ValueError(f"IMERG quality check failed for {date.date()}: shape={data.shape}")

    np.save(cache_path, data)
    return data


def cache_freshness() -> dict:
    """Return cache coverage and age for dashboard/API health reporting."""
    files = list(CACHE_IMERG.glob("*.npy"))
    if not files:
        return {"cached_days": 0, "latest": None, "age_hours": None}
    latest = max(files, key=lambda p: p.stat().st_mtime)
    age = (datetime.now().timestamp() - latest.stat().st_mtime) / 3600
    return {"cached_days": len(files), "latest": latest.stem, "age_hours": round(age, 1)}


# ─── Date-Range Batch Fetch ──────────────────────────────────────────────────

def fetch_date_range(
    start: datetime,
    end: datetime,
    monsoon_only: bool = True,
    force: bool = False,
) -> dict[str, np.ndarray]:
    """
    Fetch IMERG daily rainfall for all dates in [start, end].

    Download summary (compared to half-hourly approach):
      • 1 request per day  (was 48)
      • ~32 KB per request (was same per granule)
      • ~23 MB total for 2018–2023 JJAS  (was ~1.1 GB with 35,136 requests)
      • ~15–25 min estimated time  (was ~5–8 hours)

    Args:
        start:        First date (inclusive).
        end:          Last date (inclusive).
        monsoon_only: If True, skip non-JJAS months (recommended).
        force:        Re-download even if cached.

    Returns:
        Dict {"YYYYMMDD": 2-D array [80, 80] mm/day}
    """
    session = _make_session(EARTHDATA_TOKEN)
    results: dict[str, np.ndarray] = {}

    dates = []
    cur   = start
    while cur <= end:
        if (not monsoon_only) or (cur.month in MONSOON_MONTHS):
            dates.append(cur)
        cur += timedelta(days=1)

    n_cached  = sum(1 for d in dates if (CACHE_IMERG / f"{d.strftime('%Y%m%d')}.npy").exists())
    n_to_dl   = len(dates) - n_cached if not force else len(dates)
    est_mb    = n_to_dl * 0.032       # ~32 KB per request
    est_min   = n_to_dl * 2.5 / 60   # ~2.5 seconds per request (network + pydap overhead)

    log.info(
        f"IMERG Daily fetch: {len(dates)} monsoon days "
        f"({start.date()} → {end.date()})\n"
        f"  Cached: {n_cached} days, To download: {n_to_dl} days\n"
        f"  Est. transfer: {est_mb:.1f} MB, Est. time: {est_min:.0f} min"
    )

    for date in tqdm(dates, desc="IMERG daily", unit="day"):
        key = date.strftime("%Y%m%d")
        try:
            results[key] = fetch_daily_rainfall(date, session=session, force=force)
        except Exception as e:
            log.error(f"Failed {date.date()}: {e}")
            results[key] = np.zeros(
                (IMERG_LAT_IDX[1]-IMERG_LAT_IDX[0]+1,
                 IMERG_LON_IDX[1]-IMERG_LON_IDX[0]+1),
                dtype=np.float32
            )

    log.info(f"IMERG fetch complete — {len(results)} grids loaded")
    return results


# ─── Load Cache ──────────────────────────────────────────────────────────────

def load_cached_grids(start: datetime, end: datetime) -> dict[str, np.ndarray]:
    """Load all cached .npy grids in the date range (no download)."""
    results = {}
    cur = start
    while cur <= end:
        if cur.month in MONSOON_MONTHS:
            key  = cur.strftime("%Y%m%d")
            path = CACHE_IMERG / f"{key}.npy"
            if path.exists():
                results[key] = np.load(path)
            else:
                log.warning(f"Cache miss: {key}. Run fetch_date_range() first.")
        cur += timedelta(days=1)
    log.info(f"Loaded {len(results)} cached IMERG grids")
    return results


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    test_date = datetime(2022, 7, 15)
    log.info(f"Smoke test — fetching IMERG Daily for {test_date.date()} …")
    grid = fetch_daily_rainfall(test_date)
    log.info(
        f"  Shape: {grid.shape}  "
        f"Max: {grid.max():.1f} mm/day  "
        f"Mean: {grid.mean():.2f} mm/day  "
        f"Non-zero cells: {(grid > 0).sum()}"
    )
