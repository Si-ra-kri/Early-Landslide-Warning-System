"""
Rainfall feature engineering + IMERG × Atlas Bharat bias correction + soil threshold.

Pipeline:
  1. Load daily IMERG grids (cached .npy)
  2. [If Atlas Bharat available] Compute bias correction field via Kriging
  3. Apply bias correction → P_corrected
  4. Compute rolling accumulations (R1, R3, R7, R14, R30)
  5. Compute rainfall intensity & rate-of-change
  6. Compute Antecedent Precipitation Index (API-3, API-7)
  7. Compute Soil Saturation Proxy (SSP = API-7 / soil_FC)
  8. Compute monsoon seasonality index
  9. Fit Event-Antecedent (EA) threshold from labelled events
 10. Compute threshold exceedance flag per (cell, day)
"""

from __future__ import annotations

import logging
from datetime import datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.interpolate import griddata

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    GRID_LATS, GRID_LONS, GRID_N_LAT, GRID_N_LON,
    RAIN_WINDOWS, API_K, SSP_SOIL_FC,
    MONSOON_START_DOY, MONSOON_END_DOY, CACHE_IMERG
)

log = logging.getLogger(__name__)


# ─── 1. Stack daily grids into a time-ordered dict ───────────────────────────

def sort_grids(grids: dict[str, np.ndarray]) -> tuple[list[str], np.ndarray]:
    """
    Sort the daily IMERG grids dict by date.

    Returns:
        dates: sorted list of "YYYYMMDD" strings
        stack: 3-D array [T, nlat, nlon] in mm/day
    """
    dates = sorted(grids.keys())
    stack = np.stack([grids[d] for d in dates], axis=0)   # [T, 80, 80]
    stack = np.where(np.isnan(stack), 0.0, stack)          # fill NaN → 0
    return dates, stack


# ─── 2 + 3. IMERG × Atlas Bharat Bias Correction ─────────────────────────────

def compute_bias_field(
    atlas_df: pd.DataFrame | None,
    imerg_stack: np.ndarray,
    imerg_dates: list[str],
) -> np.ndarray:
    """
    Compute a spatial bias correction field [nlat, nlon] using Atlas Bharat stations.

    Method:
      For each station s with lat_s, lon_s:
        bias_ratio(s) = mean(P_station(s,t) / P_imerg(s,t))  over all t
      Then interpolate bias_ratio values to full 80×80 grid via IDW.

    Args:
        atlas_df:    DataFrame with columns [latitude, longitude, date_str, rainfall_mm]
                     Set to None → returns bias_field of all-ones (no correction).
        imerg_stack: 3-D array [T, nlat, nlon] in mm/day.
        imerg_dates: list of "YYYYMMDD" date strings corresponding to T.

    Returns:
        bias_field: 2-D array [nlat, nlon], values ≈ 1.0 where IMERG is accurate.
    """
    if atlas_df is None or atlas_df.empty:
        log.warning(
            "Atlas Bharat data not provided — skipping bias correction. "
            "IMERG used uncorrected (prototype limitation)."
        )
        return np.ones((GRID_N_LAT, GRID_N_LON), dtype=np.float32)

    date_idx = {d: i for i, d in enumerate(imerg_dates)}
    station_biases = []

    for _, station in atlas_df.drop_duplicates(["latitude", "longitude"]).iterrows():
        slat, slon = station["latitude"], station["longitude"]
        # Find nearest IMERG grid indices
        ilat = int(np.argmin(np.abs(GRID_LATS - slat)))
        ilon = int(np.argmin(np.abs(GRID_LONS - slon)))

        # Match station observations to IMERG dates
        ratios = []
        for _, obs in atlas_df[
            (atlas_df["latitude"] == slat) & (atlas_df["longitude"] == slon)
        ].iterrows():
            ds = obs.get("date_str") or obs["date"].strftime("%Y%m%d")
            if ds not in date_idx:
                continue
            t   = date_idx[ds]
            p_s = obs["rainfall_mm"]
            p_i = float(imerg_stack[t, ilat, ilon])
            if p_i > 1.0:   # avoid division-by-zero on dry days
                ratios.append(p_s / p_i)

        if ratios:
            station_biases.append((slat, slon, np.median(ratios)))

    if not station_biases:
        log.warning("No bias ratios computed from Atlas Bharat. Using uncorrected IMERG.")
        return np.ones((GRID_N_LAT, GRID_N_LON), dtype=np.float32)

    pts = np.array([(lat, lon) for lat, lon, _ in station_biases])
    vals = np.array([r for _, _, r in station_biases])

    # Interpolate to full grid using IDW via scipy griddata
    grid_lat_mesh, grid_lon_mesh = np.meshgrid(GRID_LATS, GRID_LONS, indexing="ij")
    bias_field = griddata(
        pts, vals,
        (grid_lat_mesh, grid_lon_mesh),
        method="linear",
        fill_value=1.0   # outside convex hull → no correction
    ).astype(np.float32)

    # Clip to reasonable range [0.3, 3.0] — extreme ratios are outliers
    bias_field = np.clip(bias_field, 0.3, 3.0)
    log.info(
        f"Bias field computed from {len(station_biases)} stations: "
        f"min={bias_field.min():.2f}, max={bias_field.max():.2f}, mean={bias_field.mean():.2f}"
    )
    return bias_field


def apply_bias_correction(
    imerg_stack: np.ndarray,
    bias_field: np.ndarray,
) -> np.ndarray:
    """
    Apply bias field to IMERG stack.
    P_corrected[t, lat, lon] = P_imerg[t, lat, lon] × bias_field[lat, lon]
    """
    return (imerg_stack * bias_field[np.newaxis, :, :]).astype(np.float32)


# ─── 4. Rolling Accumulations ─────────────────────────────────────────────────

def compute_rolling_rain(
    stack: np.ndarray,
    windows: list[int] = RAIN_WINDOWS,
) -> dict[str, np.ndarray]:
    """
    Compute rolling cumulative rainfall for each window size.

    Args:
        stack:   3-D [T, nlat, nlon] in mm/day.
        windows: list of day windows, e.g. [1, 3, 7, 14, 30].

    Returns:
        dict: "R1", "R3", … → 3-D array [T, nlat, nlon] in mm.
    """
    result = {}
    T = stack.shape[0]
    for w in windows:
        key = f"R{w}"
        rolled = np.zeros_like(stack)
        for t in range(T):
            t0 = max(0, t - w + 1)
            rolled[t] = stack[t0 : t + 1].sum(axis=0)
        result[key] = rolled
    log.info(f"Rolling accumulations computed: {list(result.keys())}")
    return result


# ─── 5. Intensity & Rate of Change ───────────────────────────────────────────

def compute_intensity(
    stack: np.ndarray,
    window_days: int = 3,
) -> np.ndarray:
    """
    Rainfall intensity: mean mm/day over a short window (proxy for mm/hr × 24).
    Returns 3-D [T, nlat, nlon].
    """
    T = stack.shape[0]
    intensity = np.zeros_like(stack)
    for t in range(T):
        t0 = max(0, t - window_days + 1)
        n  = t - t0 + 1
        intensity[t] = stack[t0 : t + 1].sum(axis=0) / n
    return intensity


def compute_rain_rate_change(stack: np.ndarray) -> np.ndarray:
    """
    Day-over-day change in daily rainfall: ΔP(t) = P(t) - P(t-1).
    Returns 3-D [T, nlat, nlon].
    """
    delta = np.zeros_like(stack)
    delta[1:] = stack[1:] - stack[:-1]
    return delta


# ─── 6. Antecedent Precipitation Index ───────────────────────────────────────

def compute_api(
    stack: np.ndarray,
    K: float = API_K,
    window: int = 30,
) -> np.ndarray:
    """
    Antecedent Precipitation Index (decaying memory):
      API(t) = Σ_{k=0}^{window} K^k × P(t-k)

    Higher API → more antecedent moisture → higher soil saturation risk.

    Returns:
        3-D [T, nlat, nlon] in mm.
    """
    T = stack.shape[0]
    api = np.zeros_like(stack)
    weights = K ** np.arange(window + 1)   # [1, K, K², …]

    for t in range(T):
        total = np.zeros(stack.shape[1:], dtype=np.float32)
        for k, w in enumerate(weights):
            if t - k < 0:
                break
            total += w * stack[t - k]
        api[t] = total

    log.debug(f"API computed with K={K}, window={window}d")
    return api.astype(np.float32)


# ─── 7. Soil Saturation Proxy ─────────────────────────────────────────────────

def compute_ssp(
    api: np.ndarray,
    soil_fc: float = SSP_SOIL_FC,
) -> np.ndarray:
    """
    Soil Saturation Proxy: SSP = API / soil_fc  (clamped to [0, 1])
    Higher SSP → soil closer to saturation → higher landslide susceptibility.

    soil_fc (mm): field capacity proxy. Default 100 mm is a starting estimate;
    refine with actual soil texture data (clay soils ~150 mm, sandy ~60 mm).

    Returns:
        3-D [T, nlat, nlon] in [0, 1].
    """
    return np.clip(api / soil_fc, 0.0, 1.0).astype(np.float32)


# ─── 8. Monsoon Seasonality Index ─────────────────────────────────────────────

def compute_seasonality(
    dates: list[str],
    n_lat: int = GRID_N_LAT,
    n_lon: int = GRID_N_LON,
) -> np.ndarray:
    """
    Monsoon phase index [0, 1] based on day-of-year.
    Peak = 1.0 around DOY 200 (mid-July), tails off at season edges.

    Returns:
        3-D [T, nlat, nlon] — same value repeated spatially.
    """
    doys = np.array([datetime.strptime(d, "%Y%m%d").timetuple().tm_yday for d in dates])
    season_centre = (MONSOON_START_DOY + MONSOON_END_DOY) / 2
    season_half   = (MONSOON_END_DOY - MONSOON_START_DOY) / 2
    # Gaussian-shaped index centred on peak of monsoon
    idx = np.exp(-0.5 * ((doys - season_centre) / season_half) ** 2)
    # Broadcast to [T, nlat, nlon]
    return np.broadcast_to(
        idx[:, np.newaxis, np.newaxis],
        (len(dates), n_lat, n_lon)
    ).copy().astype(np.float32)


# ─── 9. Empirical EA Threshold Fitting ───────────────────────────────────────

def fit_ea_threshold(
    event_api7: np.ndarray,
    event_rain: np.ndarray,
    percentile: int = 10,
) -> tuple[float, float]:
    """
    Fit Event-Antecedent (EA) rainfall threshold from labelled events.

    For each event, we have:
      - event_api7: 7-day API at the event (antecedent wetness proxy)
      - event_rain: day-of-event rainfall (triggering rainfall)

    The threshold is defined as the lower-bound line in (API-7, rain) space
    such that ~90% of events lie above it.

    Args:
        event_api7: 1-D array of API-7 values at event cells/dates.
        event_rain: 1-D array of event-day rainfall at same cells/dates.
        percentile: lower percentile for threshold (default 10 → conservative).

    Returns:
        (T_api, T_rain): scalar thresholds.
        A cell is flagged if API-7 > T_api AND rain > T_rain.
    """
    T_api  = float(np.percentile(event_api7, percentile))
    T_rain = float(np.percentile(event_rain, percentile))
    log.info(
        f"EA threshold fitted: API-7 > {T_api:.1f} mm  AND  "
        f"event_rain > {T_rain:.1f} mm"
    )
    return T_api, T_rain


def compute_threshold_flag(
    api7_stack: np.ndarray,
    rain_stack: np.ndarray,
    T_api: float,
    T_rain: float,
) -> np.ndarray:
    """
    Binary threshold exceedance flag [0/1] per (t, lat, lon).
    1 → both API-7 > T_api AND daily rain > T_rain (critical condition).
    """
    return ((api7_stack > T_api) & (rain_stack > T_rain)).astype(np.float32)


# ─── 10. Master Function ──────────────────────────────────────────────────────

def build_rainfall_features(
    grids: dict[str, np.ndarray],
    atlas_df: pd.DataFrame | None = None,
    T_api: float | None = None,
    T_rain: float | None = None,
) -> tuple[list[str], dict[str, np.ndarray]]:
    """
    End-to-end rainfall feature computation.

    Args:
        grids:    Dict "YYYYMMDD" → 2-D [80, 80] mm/day from IMERG.
        atlas_df: Atlas Bharat station data for bias correction (or None).
        T_api:    Pre-fitted API threshold (None → skip threshold flag).
        T_rain:   Pre-fitted rain threshold (None → skip threshold flag).

    Returns:
        (dates, features_dict)
        dates: sorted list of "YYYYMMDD"
        features_dict: each key → 3-D array [T, 80, 80]
          Keys: R1, R3, R7, R14, R30, intensity, rain_delta,
                api_3, api_7, ssp, seasonality, threshold_flag (if thresholds given)
    """
    dates, raw_stack = sort_grids(grids)

    # Step 2+3: Bias correction
    bias_field   = compute_bias_field(atlas_df, raw_stack, dates)
    corr_stack   = apply_bias_correction(raw_stack, bias_field)

    # Step 4: Rolling windows
    rolling = compute_rolling_rain(corr_stack)

    # Step 5: Intensity & delta
    intensity  = compute_intensity(corr_stack)
    rain_delta = compute_rain_rate_change(corr_stack)

    # Step 6: API
    api_full = compute_api(corr_stack, K=API_K, window=30)
    api_3    = compute_api(corr_stack, K=API_K, window=3)
    api_7    = compute_api(corr_stack, K=API_K, window=7)

    # Step 7: SSP
    ssp = compute_ssp(api_7)

    # Step 8: Seasonality
    season = compute_seasonality(dates)

    features = {
        **rolling,           # R1, R3, R7, R14, R30
        "intensity":    intensity,
        "rain_delta":   rain_delta,
        "api_3":        api_3,
        "api_7":        api_7,
        "ssp":          ssp,
        "seasonality":  season,
    }

    # Step 10: Threshold flag (only if thresholds are pre-fitted)
    if T_api is not None and T_rain is not None:
        features["threshold_flag"] = compute_threshold_flag(
            api_7, rolling["R1"], T_api, T_rain
        )

    log.info(f"Rainfall features built: {list(features.keys())} over {len(dates)} days")
    return dates, features
