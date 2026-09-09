"""
Feature matrix builder.

Combines:
  - Terrain features (static, per grid cell)
  - Rainfall features (dynamic, per grid cell × day)
  - Landslide labels (1 = event, 0 = generated negative)

Output: pandas DataFrame with one row per (grid_lat, grid_lon, date).
Saved to outputs/feature_matrix.csv for model training.
"""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd
from tqdm import tqdm

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    GRID_LATS, GRID_LONS, GRID_N_LAT, GRID_N_LON,
    NEGATIVE_RATIO, RANDOM_STATE, OUTPUT_DIR, DATA_DIR,
    TRAIN_YEARS, VAL_YEAR, TEST_YEAR, MONSOON_MONTHS
)

log = logging.getLogger(__name__)

FEATURE_MATRIX_PATH = OUTPUT_DIR / "feature_matrix.csv"


# ─── Terrain → flat table ────────────────────────────────────────────────────

def terrain_to_frame(
    terrain_feats: dict[str, np.ndarray],
) -> pd.DataFrame:
    """
    Convert 2-D terrain feature grids to a flat DataFrame indexed by grid cell.

    Returns:
        DataFrame with columns: grid_lat, grid_lon, elevation, slope, …
        Shape: (n_cells, n_terrain_features + 2)
    """
    lat_grid, lon_grid = np.meshgrid(GRID_LATS, GRID_LONS, indexing="ij")
    rows = {
        "grid_lat": lat_grid.flatten(),
        "grid_lon": lon_grid.flatten(),
    }
    for name, arr in terrain_feats.items():
        rows[name] = arr.flatten()
    return pd.DataFrame(rows)


# ─── Positive samples (from inventory) ───────────────────────────────────────

def _lookup_features(
    grid_lat: float,
    grid_lon: float,
    date_str: str,
    dates: list[str],
    rain_feats: dict[str, np.ndarray],
    terrain_row: pd.Series,
) -> dict | None:
    """
    Extract all features for a single (grid_lat, grid_lon, date) event.
    Returns None if the date is not in the rainfall feature set.
    """
    if date_str not in dates:
        return None
    t    = dates.index(date_str)
    ilat = int(np.argmin(np.abs(GRID_LATS - grid_lat)))
    ilon = int(np.argmin(np.abs(GRID_LONS - grid_lon)))

    row = {"grid_lat": grid_lat, "grid_lon": grid_lon, "date": date_str}
    # Terrain (static)
    for col in terrain_row.index:
        if col not in ("grid_lat", "grid_lon"):
            row[col] = terrain_row[col]
    # Rainfall (dynamic)
    for fname, arr in rain_feats.items():
        row[fname] = float(arr[t, ilat, ilon])
    return row


def build_positive_samples(
    inventory: pd.DataFrame,
    dates: list[str],
    rain_feats: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
) -> pd.DataFrame:
    """
    Build feature rows for all labelled landslide events (label=1).
    """
    terrain_idx = terrain_df.set_index(["grid_lat", "grid_lon"])
    rows = []

    for _, event in tqdm(inventory.iterrows(), total=len(inventory), desc="Positive samples"):
        glat = event["grid_lat"]
        glon = event["grid_lon"]
        ds   = event["date"].strftime("%Y%m%d")
        try:
            t_row = terrain_idx.loc[(glat, glon)]
        except KeyError:
            continue
        feat = _lookup_features(glat, glon, ds, dates, rain_feats, t_row)
        if feat is not None:
            feat["label"] = 1
            feat["source"] = event.get("source", "unknown")
            rows.append(feat)

    df = pd.DataFrame(rows)
    log.info(f"Positive samples: {len(df)}")
    return df


# ─── Negative samples ────────────────────────────────────────────────────────

def build_negative_samples(
    positive_df: pd.DataFrame,
    dates: list[str],
    rain_feats: dict[str, np.ndarray],
    terrain_df: pd.DataFrame,
    ratio: int = NEGATIVE_RATIO,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """
    Generate pseudo-negative samples (no-event days) balanced against positives.

    Strategy:
      - Sample random (grid_lat, grid_lon, date) triples from cells that are NOT
        in the positive set for that date.
      - Prefer cells with moderate R7 rainfall (> P25) to make hard negatives.

    Returns:
        DataFrame with label=0 rows.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    # ── Handle empty positive set gracefully ──────────────────────────────────
    if len(positive_df) == 0 or "grid_lat" not in positive_df.columns:
        # No positives → generate n_neg negatives from the full grid
        n_neg = max(ratio * 100, 500)   # sensible floor when no positives exist
        pos_set: set = set()
    else:
        n_neg  = len(positive_df) * ratio
        pos_set = set(zip(
            positive_df["grid_lat"],
            positive_df["grid_lon"],
            positive_df["date"],
        ))

    rows = []
    attempts = 0
    max_attempts = int(n_neg) * 20

    # Pre-compute R7 mean for preferential sampling of wet cells
    r7_mean   = rain_feats["R7"].mean(axis=0)   # [nlat, nlon]
    r7_thresh = np.percentile(r7_mean, 25)
    wet_mask  = r7_mean > r7_thresh

    lat_idx_pool = np.where(wet_mask.any(axis=1))[0]
    lon_idx_pool = np.where(wet_mask.any(axis=0))[0]

    # Fallback: if wet-mask excludes all cells, use all grid indices
    if len(lat_idx_pool) == 0:
        lat_idx_pool = np.arange(GRID_N_LAT)
    if len(lon_idx_pool) == 0:
        lon_idx_pool = np.arange(GRID_N_LON)

    terrain_idx = terrain_df.set_index(["grid_lat", "grid_lon"])

    while len(rows) < n_neg and attempts < max_attempts:
        attempts += 1
        ilat = int(rng.choice(lat_idx_pool))
        ilon = int(rng.choice(lon_idx_pool))
        glat = float(GRID_LATS[ilat])
        glon = float(GRID_LONS[ilon])
        ds   = rng.choice(dates)

        if (glat, glon, ds) in pos_set:
            continue

        try:
            t_row = terrain_idx.loc[(glat, glon)]
        except KeyError:
            continue

        feat = _lookup_features(glat, glon, ds, dates, rain_feats, t_row)
        if feat is None:
            continue
        feat["label"]  = 0
        feat["source"] = "generated_negative"
        rows.append(feat)

    df = pd.DataFrame(rows)
    log.info(f"Negative samples: {len(df)}  (ratio 1:{ratio})")
    return df


def _synthetic_positives(
    terrain_feats: dict[str, np.ndarray],
    rain_feats: dict[str, np.ndarray],
    dates: list[str],
    terrain_df: pd.DataFrame,
    n: int = 200,
    rng: np.random.Generator | None = None,
) -> pd.DataFrame:
    """
    Generate synthetic positive events from the highest-risk cells.
    Used ONLY when no real inventory is available (GLC download failed).

    Selects top-n cells by combined (slope * API-7) score, then picks random
    monsoon dates within training years for each cell.
    """
    if rng is None:
        rng = np.random.default_rng(RANDOM_STATE)

    slope  = terrain_feats.get("slope", np.zeros((GRID_N_LAT, GRID_N_LON)))
    api7   = rain_feats["api_7"].mean(axis=0)
    risk   = slope * api7
    flat   = risk.ravel()
    top_idx = np.argsort(flat)[-n * 3:][::-1]   # top 3n candidates
    top_idx = rng.choice(top_idx, size=min(n, len(top_idx)), replace=False)

    # Only training-year monsoon dates
    train_dates = [d for d in dates
                   if int(d[:4]) in TRAIN_YEARS and int(d[4:6]) in MONSOON_MONTHS]
    if not train_dates:
        train_dates = dates

    terrain_idx = terrain_df.set_index(["grid_lat", "grid_lon"])
    rows = []
    for flat_i in top_idx:
        ilat, ilon = divmod(int(flat_i), GRID_N_LON)
        glat = float(GRID_LATS[ilat])
        glon = float(GRID_LONS[ilon])
        ds   = rng.choice(train_dates)
        try:
            t_row = terrain_idx.loc[(glat, glon)]
        except KeyError:
            continue
        feat = _lookup_features(glat, glon, ds, dates, rain_feats, t_row)
        if feat is None:
            continue
        feat["label"]  = 1
        feat["source"] = "synthetic_positive"
        rows.append(feat)

    df = pd.DataFrame(rows)
    log.info(f"Synthetic positive samples: {len(df)}  (GLC fallback)")
    return df


# ─── Master Builder ──────────────────────────────────────────────────────────

def build_feature_matrix(
    inventory: pd.DataFrame,
    dates: list[str],
    rain_feats: dict[str, np.ndarray],
    terrain_feats: dict[str, np.ndarray],
    atlas_df: pd.DataFrame | None = None,
    save: bool = True,
) -> pd.DataFrame:
    """
    Build the complete feature matrix combining positives and negatives.
    When inventory is empty (GLC unavailable), generates synthetic positives
    from high-slope + high-rainfall cells so the pipeline can still run.
    """
    log.info("Building feature matrix ...")
    terrain_df = terrain_to_frame(terrain_feats)

    positives = build_positive_samples(inventory, dates, rain_feats, terrain_df)

    # ── Synthetic positives when no real events are available ─────────────────
    if len(positives) == 0:
        log.warning(
            "No positive samples from inventory. Generating SYNTHETIC positives\n"
            "  from top-rainfall + top-slope cells for pipeline testing.\n"
            "  Results will NOT be scientifically valid — provide real labels."
        )
        positives = _synthetic_positives(terrain_feats, rain_feats, dates, terrain_df)

    negatives = build_negative_samples(positives, dates, rain_feats, terrain_df)

    df = pd.concat([positives, negatives], ignore_index=True)

    df = df.sample(frac=1, random_state=RANDOM_STATE).reset_index(drop=True)

    # Parse date for splitting
    df["year"]  = df["date"].apply(lambda d: int(d[:4]))
    df["month"] = df["date"].apply(lambda d: int(d[4:6]))

    # Drop rows with any NaN feature (can happen at DEM edges)
    feature_cols = [c for c in df.columns if c not in ("label", "source", "date", "year", "month")]
    before = len(df)
    df = df.dropna(subset=feature_cols)
    if len(df) < before:
        log.warning(f"Dropped {before - len(df)} rows with NaN features (DEM edge cells).")

    if save:
        df.to_csv(FEATURE_MATRIX_PATH, index=False)
        log.info(f"Feature matrix saved → {FEATURE_MATRIX_PATH}  shape={df.shape}")

    log.info(
        f"Feature matrix complete: {len(df)} rows, "
        f"{df['label'].sum():.0f} positives, {(1-df['label']).sum():.0f} negatives"
    )
    return df


def get_feature_columns(df: pd.DataFrame) -> list[str]:
    """Return the ML feature column names (excluding meta-columns)."""
    exclude = {"label", "source", "date", "year", "month", "grid_lat", "grid_lon"}
    return [c for c in df.columns if c not in exclude]


def temporal_split(
    df: pd.DataFrame,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """
    Split feature matrix into train / val / test by year.

    Returns:
        (train_df, val_df, test_df)
    """
    train = df[df["year"].isin(TRAIN_YEARS)].copy()
    val   = df[df["year"] == VAL_YEAR].copy()
    test  = df[df["year"] == TEST_YEAR].copy()
    log.info(
        f"Split → train: {len(train)} | val: {len(val)} | test: {len(test)}"
    )
    return train, val, test


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO)
    log.info("Feature builder module loaded. Run run_pipeline.py for full build.")
