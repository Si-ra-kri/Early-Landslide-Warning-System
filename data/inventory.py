"""
Landslide event inventory loader.

Priority order:
  1. NSEDR CSV  (place at data_files/nsedr_events.csv)
  2. NASA Global Landslide Catalog (auto-downloaded, public)

Both are filtered to NE India (BBOX) and snapped to the 0.1° IMERG grid.
Labels are combined and deduplicated by (grid_lat, grid_lon, date).
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
import requests

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    BBOX, GRID_LATS, GRID_LONS, GRID_RES_DEG,
    NASA_GLC_URL, GLC_CACHE_PATH, NSEDR_PATH,
    MONSOON_MONTHS, TRAIN_YEARS, VAL_YEAR, TEST_YEAR
)

log = logging.getLogger(__name__)

NE_STATES = [
    "Assam", "Meghalaya", "Mizoram", "Manipur", "Nagaland",
    "Arunachal Pradesh", "Tripura", "Sikkim",
    # also match partial names in GLC
    "Arunachal", "Arunchal",
]


# ─── Snap to grid ────────────────────────────────────────────────────────────

def _snap_to_grid(lat: float, lon: float) -> tuple[float, float] | None:
    """
    Snap a point (lat, lon) to the nearest 0.1° IMERG grid cell centre.
    Returns None if the point is outside the study BBOX.
    """
    if not (BBOX["south"] <= lat <= BBOX["north"] and
            BBOX["west"]  <= lon <= BBOX["east"]):
        return None
    glat = GRID_LATS[np.argmin(np.abs(GRID_LATS - lat))]
    glon = GRID_LONS[np.argmin(np.abs(GRID_LONS - lon))]
    return float(glat), float(glon)


# ─── NASA Global Landslide Catalog ──────────────────────────────────────────

def download_glc(force: bool = False) -> pd.DataFrame:
    """
    Download NASA Global Landslide Catalog CSV (public, no auth).
    Tries multiple URLs in order — the NASA Socrata endpoint has moved over time.
    Filters to NE India BBOX and monsoon months.
    """
    if GLC_CACHE_PATH.exists() and not force:
        log.info(f"Using cached GLC: {GLC_CACHE_PATH}")
        df = pd.read_csv(GLC_CACHE_PATH, low_memory=False)
        return _filter_glc(df)

    # Multiple fallback URLs — NASA has reorganised Socrata endpoints
    glc_urls = [
        # Socrata rows export (original)
        "https://data.nasa.gov/api/views/h9d8-neg4/rows.csv?accessType=DOWNLOAD",
        # Socrata REST API with high row limit
        "https://data.nasa.gov/resource/h9d8-neg4.csv?$limit=100000",
        # Alternative dataset ID seen in NASA EarthData catalog
        "https://data.nasa.gov/resource/dd9e-wu2v.csv?$limit=100000",
        # Figshare mirror (hosted by GLC maintainers)
        "https://figshare.com/ndownloader/files/12118197",
    ]

    last_error = None
    for url in glc_urls:
        try:
            log.info(f"Trying GLC URL: {url}")
            resp = requests.get(url, timeout=120)
            resp.raise_for_status()
            GLC_CACHE_PATH.parent.mkdir(parents=True, exist_ok=True)
            GLC_CACHE_PATH.write_bytes(resp.content)
            df = pd.read_csv(GLC_CACHE_PATH, low_memory=False)
            log.info(f"  Downloaded {len(df):,} global events → {GLC_CACHE_PATH}")
            return _filter_glc(df)
        except Exception as e:
            log.warning(f"  Failed ({url}): {e}")
            last_error = e
            continue

    raise RuntimeError(f"All GLC URLs failed. Last error: {last_error}")


def _filter_glc(df: pd.DataFrame) -> pd.DataFrame:
    """Filter GLC to NE India, parse dates, snap to grid."""
    # Column names vary by GLC version — normalise
    col_map = {
        "latitude":  ["latitude", "lat", "event_latitude"],
        "longitude": ["longitude", "lon", "lng", "event_longitude"],
        "date":      ["event_date", "date", "occurred_date"],
        "country":   ["country_name", "country"],
        "location":  ["event_location", "location_description", "location"],
        "landslide_type": ["landslide_type", "type"],
    }
    rename = {}
    for std, candidates in col_map.items():
        for c in candidates:
            if c in df.columns:
                rename[c] = std
                break
    df = df.rename(columns=rename)

    # Keep only India events as a first filter
    if "country" in df.columns:
        df = df[df["country"].str.contains("India", case=False, na=False)]

    # Spatial filter to study BBOX
    df = df.dropna(subset=["latitude", "longitude"])
    df = df[
        (df["latitude"]  >= BBOX["south"]) & (df["latitude"]  <= BBOX["north"]) &
        (df["longitude"] >= BBOX["west"])  & (df["longitude"] <= BBOX["east"])
    ].copy()

    # Parse dates
    df["date"] = pd.to_datetime(df["date"], errors="coerce", infer_datetime_format=True)
    df = df.dropna(subset=["date"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["doy"]   = df["date"].dt.dayofyear

    # Monsoon filter
    df = df[df["month"].isin(MONSOON_MONTHS)]

    # Snap to 0.1° grid
    snapped = df.apply(
        lambda r: _snap_to_grid(r["latitude"], r["longitude"]), axis=1
    )
    df = df[snapped.notna()].copy()
    df[["grid_lat", "grid_lon"]] = pd.DataFrame(
        snapped[snapped.notna()].tolist(), index=df.index
    )

    df["source"] = "NASA_GLC"
    log.info(f"GLC → {len(df)} NE India monsoon-season events after filtering")
    return df[["date", "year", "month", "doy", "latitude", "longitude",
               "grid_lat", "grid_lon", "source"]].reset_index(drop=True)


# ─── NSEDR ──────────────────────────────────────────────────────────────────

def load_nsedr() -> pd.DataFrame | None:
    """
    Load NSEDR events CSV if available at data_files/nsedr_events.csv.
    Expected columns: latitude, longitude, date, [district, state]
    Returns None if file not found.
    """
    if not NSEDR_PATH.exists():
        log.warning(
            f"NSEDR file not found at {NSEDR_PATH}. "
            "Place nsedr_events.csv there for additional labels."
        )
        return None

    df = pd.read_csv(NSEDR_PATH)
    log.info(f"Loaded NSEDR: {len(df)} raw events")

    # Flexible column parsing
    for col in df.columns:
        if "lat" in col.lower():
            df = df.rename(columns={col: "latitude"})
        if "lon" in col.lower():
            df = df.rename(columns={col: "longitude"})
        if "date" in col.lower() and "date" not in df.columns:
            df = df.rename(columns={col: "date"})

    df["date"]  = pd.to_datetime(df["date"], errors="coerce", infer_datetime_format=True)
    df          = df.dropna(subset=["date", "latitude", "longitude"])
    df["year"]  = df["date"].dt.year
    df["month"] = df["date"].dt.month
    df["doy"]   = df["date"].dt.dayofyear
    df          = df[df["month"].isin(MONSOON_MONTHS)]

    # Spatial filter
    df = df[
        (df["latitude"]  >= BBOX["south"]) & (df["latitude"]  <= BBOX["north"]) &
        (df["longitude"] >= BBOX["west"])  & (df["longitude"] <= BBOX["east"])
    ].copy()

    # Snap to grid
    snapped = df.apply(
        lambda r: _snap_to_grid(r["latitude"], r["longitude"]), axis=1
    )
    df = df[snapped.notna()].copy()
    df[["grid_lat", "grid_lon"]] = pd.DataFrame(
        snapped[snapped.notna()].tolist(), index=df.index
    )
    df["source"] = "NSEDR"

    log.info(f"NSEDR → {len(df)} NE India monsoon events after filtering")
    return df[["date", "year", "month", "doy", "latitude", "longitude",
               "grid_lat", "grid_lon", "source"]].reset_index(drop=True)


# ─── Merged Inventory ────────────────────────────────────────────────────────

def load_inventory(force_download: bool = False) -> pd.DataFrame:
    """
    Load and merge all available label sources.
    Deduplicates by (grid_lat, grid_lon, date).

    Returns:
        DataFrame with columns:
          date, year, month, doy, grid_lat, grid_lon, source, label=1
    """
    frames = []

    # NASA GLC (always tried)
    try:
        glc = download_glc(force=force_download)
        frames.append(glc)
    except Exception as e:
        log.error(f"Failed to load NASA GLC: {e}")

    # NSEDR (optional)
    nsedr = load_nsedr()
    if nsedr is not None:
        frames.append(nsedr)

    if not frames:
        log.warning(
            "No landslide inventory could be loaded from GLC or NSEDR.\n"
            "  Pipeline will continue with ZERO positive labels.\n"
            "  Model training will use only negative samples — results will be meaningless.\n"
            "  To fix: provide data_files/nsedr_events.csv OR restore internet access."
        )
        # Return empty DataFrame with correct schema so pipeline doesn't crash
        empty = pd.DataFrame(columns=[
            "date", "year", "month", "doy", "grid_lat", "grid_lon", "source", "label"
        ])
        empty = empty.astype({
            "year": int, "month": int, "doy": int,
            "grid_lat": float, "grid_lon": float, "label": int
        })
        return empty


    df = pd.concat(frames, ignore_index=True)

    # Deduplicate same (grid_lat, grid_lon, date) across sources
    df["date_str"] = df["date"].dt.strftime("%Y%m%d")
    before = len(df)
    df = df.drop_duplicates(subset=["grid_lat", "grid_lon", "date_str"], keep="first")
    log.info(f"Inventory: {before} raw → {len(df)} unique (grid_lat, grid_lon, date) events")

    df["label"] = 1
    return df.reset_index(drop=True)


def split_inventory(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Temporal train / val / test split using config years.

    Returns:
        (train_df, val_df, test_df)
    """
    train = df[df["year"].isin(TRAIN_YEARS)].copy()
    val   = df[df["year"] == VAL_YEAR].copy()
    test  = df[df["year"] == TEST_YEAR].copy()
    log.info(
        f"Inventory split → train: {len(train)}, val: {len(val)}, test: {len(test)}"
    )
    return train, val, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    inv = load_inventory()
    print(inv.head())
    print(f"\nTotal events: {len(inv)}")
    print(f"Years: {sorted(inv['year'].unique())}")
    print(f"Sources: {inv['source'].value_counts().to_dict()}")
