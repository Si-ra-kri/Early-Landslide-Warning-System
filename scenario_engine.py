"""Phase 2C - Scenario-based warning demonstration engine.

Everything in this module is a DEMONSTRATION aid.  It computes, from the
*final Phase 1 zones* and the cached IMERG-Daily series, zone-specific
historical rainfall regimes and derives scenario severity classes.  The
classes describe where a hypothetical rainfall amount sits within a zone's
own historical distribution.  They are NOT empirically validated landslide
trigger thresholds, and NOT probabilities.  See scenario_meta.json
"credibility" for the full wording.
"""

from __future__ import annotations

import json
import numpy as np
import pandas as pd

from config import TRAIN_YEARS, VAL_YEAR
from data.prep_state_data import (
    AP_IMERG_DIR,
    IMERG_LAT_START,
    IMERG_LAT_END,
    IMERG_LON_START,
    IMERG_LON_END,
)

# ---------------------------------------------------------------------------
# Scenario configuration (kept explicit and configurable, mirroring the spec)
# ---------------------------------------------------------------------------

SEVERITY_BANDS = {
    "NORMAL":  {"min_pctl": 0.0000, "max_pctl": 0.7500, "color": "#2e7d32"},
    "WATCH":   {"min_pctl": 0.7500, "max_pctl": 0.9000, "color": "#f9a825"},
    "WARNING": {"min_pctl": 0.9000, "max_pctl": 0.9500, "color": "#ef6c00"},
    "HIGH":    {"min_pctl": 0.9500, "max_pctl": 1.0001, "color": "#c62828"},
}
SEVERITY_ORDER = ["NORMAL", "WATCH", "WARNING", "HIGH"]

SEVERITY_BAND_POINTS = (0.0, 0.75, 0.90, 0.95, 1.0)

# Demonstration combination matrix: rainfall severity x baseline susceptibility.
PRIORITY_MATRIX = {
    ("NORMAL", "LOW"):       "NORMAL",
    ("NORMAL", "MODERATE"):  "NORMAL",
    ("NORMAL", "HIGH"):      "WATCH",
    ("WATCH", "LOW"):        "WATCH",
    ("WATCH", "MODERATE"):   "WATCH",
    ("WATCH", "HIGH"):       "WARNING",
    ("WARNING", "LOW"):      "WARNING",
    ("WARNING", "MODERATE"): "WARNING",
    ("WARNING", "HIGH"):     "HIGH",
    ("HIGH", "LOW"):         "HIGH",
    ("HIGH", "MODERATE"):    "HIGH",
    ("HIGH", "HIGH"):        "HIGH",
}
PRIORITY_ORDER = ["NORMAL", "WATCH", "WARNING", "HIGH"]

# Susceptibility composite from zonal mean features (robust-normalised).
SUSCEPTIBILITY_WEIGHTS = {"dem_slope_deg": 0.60, "dem_tri": 0.40}
SUSCEPTIBILITY_BANDS = {"LOW": 0.60, "MODERATE": 0.85, "HIGH": 1.01}

# Rainfall-climatology fallback bands for R24 unless zone series available.
RAIN_PRESETS = {
    "NORMAL":      0.50,
    "HEAVY":       0.75,
    "VERY_HEAVY":  0.90,
    "EXTREME":     0.95,
}

RAIN_YEARS = sorted([int(y) for y in set(list(TRAIN_YEARS) + [VAL_YEAR])])

CDF_POINTS = np.array([1, 5, 10, 25, 50, 75, 90, 95, 99], dtype=np.float64)


def severity_for_percentile(pctl: float) -> str:
    """Map a historical-percentile position (0..1) to a severity class."""
    if pctl >= 0.95:
        return "HIGH"
    if pctl >= 0.90:
        return "WARNING"
    if pctl >= 0.75:
        return "WATCH"
    return "NORMAL"


def severity_index(sev: str) -> int:
    return SEVERITY_ORDER.index(sev)


def priority_for(sev: str, susc: str) -> str:
    return PRIORITY_MATRIX[(sev, susc)]


# ---------------------------------------------------------------------------
# Zone rainfall regimes from cached IMERG-Daily series
# ---------------------------------------------------------------------------

def load_cells() -> pd.DataFrame:
    """Final 1 km analysis grid with zone assignment (final Phase 1 zones)."""
    path = "outputs/zoning/final_grid_features.csv"
    cells = pd.read_csv(path)
    cells = cells[cells["zone_id"].notna()].copy()
    return cells


def zone_index(cells: pd.DataFrame) -> tuple[list[str], np.ndarray]:
    """Ordered unique zone ids and an index array mapping cell rows -> zones."""
    zids = sorted(cells["zone_id"].unique())
    zmap = {z: i for i, z in enumerate(zids)}
    zi = np.array([zmap[z] for z in cells["zone_id"]], dtype=np.int64)
    return zids, zi


def zone_daily_arrays(cells: pd.DataFrame) -> tuple[np.ndarray, np.ndarray, list]:
    """Zone-mean daily rainfall series over RAIN_YEARS.

    Returns (zone_daily: float32 [n_zones, n_days], dates: list[str]).
    Mirrors the assignment used for the regime features (nearest 0.1° cell,
    [n_lat, n_lon] grid), but aggregates to the zone mean *per day* so the
    historical distribution is over zone-days, not cell-days.
    """
    zids, zi = zone_index(cells)
    n_zones = len(zids)

    lat_idx = np.array([round((la + 89.95) / 0.1) - IMERG_LAT_START
                        for la in cells["centroid_lat"]], dtype=np.int64)
    lon_idx = np.array([round((lo + 179.95) / 0.1) - IMERG_LON_START
                        for lo in cells["centroid_lon"]], dtype=np.int64)
    valid = ((lat_idx >= 0)
             & (lat_idx < (IMERG_LAT_END - IMERG_LAT_START + 1))
             & (lon_idx >= 0)
             & (lon_idx < (IMERG_LON_END - IMERG_LON_START + 1)))
    lat_idx = np.where(valid, lat_idx, 0)
    lon_idx = np.where(valid, lon_idx, 0)

    files = sorted(
        p for p in AP_IMERG_DIR.glob("*.npy") if int(p.stem[:4]) in set(RAIN_YEARS)
    )
    if not files:
        raise FileNotFoundError(
            f"No cached IMERG grids for years {RAIN_YEARS} in {AP_IMERG_DIR}"
        )

    counts = np.bincount(zi, minlength=n_zones).astype(np.float64)
    n_days = len(files)
    zone_daily = np.empty((n_zones, n_days), dtype=np.float32)
    dates = []
    for k, f in enumerate(files):
        arr = np.load(f)  # [n_lat, n_lon]
        vals = arr[lat_idx, lon_idx]
        sums = np.bincount(zi, weights=vals, minlength=n_zones)
        zone_daily[:, k] = (sums / counts).astype(np.float32)
        dates.append(f.stem)
    return zone_daily, np.array(dates), files


def rolling_72(daily: np.ndarray) -> np.ndarray:
    """3-day rolling sum ending on each day (R72 ~ 72-hour accumulation)."""
    z = daily.astype(np.float64)
    cs = np.concatenate([np.zeros((z.shape[0], 2)), np.cumsum(z, axis=1)], axis=1)
    return cs[:, 3:] - cs[:, :-3]


def regime_percentiles(daily: np.ndarray, qs: list[float]) -> np.ndarray:
    """Percentiles (over days) per zone. Returns [n_zones, len(qs)]."""
    return np.percentile(daily, qs, axis=1).T


def cdf_values(daily: np.ndarray, points: np.ndarray = CDF_POINTS) -> np.ndarray:
    """Per-zone rainfall values at the CDF_POINTS percentiles. [n_zones, P]."""
    return np.percentile(daily, points, axis=1).T


def percentile_position_from_cdf(value: float, cdf_pts: np.ndarray, cdf_vals: np.ndarray) -> float:
    """Interpolate the (0..100) position of `value` inside a zone's CDF.

    Offline interpolation mirrors the empirical distribution; clamped to the
    [1,99] percentile window the stored CDF covers.
    """
    pts, vals = cdf_pts, np.asarray(cdf_vals)
    if value <= vals[0]:
        return 1.0
    if value >= vals[-1]:
        return 99.0
    i = int(np.searchsorted(vals, value, side="right")) - 1
    i = min(max(i, 0), len(vals) - 2)
    frac = (value - vals[i]) / (vals[i + 1] - vals[i])
    return pts[i] + frac * (pts[i + 1] - pts[i])


# ---------------------------------------------------------------------------
# Susceptibility index (zonal mean terrain proxies), demonstration aid only
# ---------------------------------------------------------------------------

def susceptibility_score(zm: pd.DataFrame) -> pd.DataFrame:
    """Robust-normalised composite index from configured zonal-mean features.

    Returns a copy of `zm` with `susc_score` (0..1) and `susc_class`
    (LOW/MODERATE/HIGH) added.
    """
    df = zm.copy()
    score = pd.Series(0.0, index=df.index)
    for feat, w in SUSCEPTIBILITY_WEIGHTS.items():
        x = df[feat]
        lo, med, hi = x.quantile(0.10), x.median(), x.quantile(0.90)
        span = max(hi - lo, 1e-6)
        normalized = ((x - med) / span).clip(0.0, 1.0)
        score = score + w * normalized
    df["susc_score"] = score

    def _band(s: float) -> str:
        for name, cut in SUSCEPTIBILITY_BANDS.items():
            if s < cut:
                return name
        return "HIGH"

    df["susc_class"] = df["susc_score"].map(_band)
    return df


# ---------------------------------------------------------------------------
# Classifier: assembled zone meta rows -> scenario result
# ---------------------------------------------------------------------------

def classify_zone(r24_mm: float, r72_mm: float, meta_tbl: pd.DataFrame) -> pd.DataFrame:
    """Classify every zone for a hypothetical 24-h / 72-h rainfall scenario.

    `meta_tbl` must carry per-zone `r24_cdf`/`r72_cdf` (lists), `cdf_pts`
    plus `susc_class`/`susc_score`.  Returns a result frame with percentile
    positions, severity, susceptibility and the demonstration priority.
    """
    res = meta_tbl.copy().reset_index(drop=True)
    n = len(res)

    def _as_col(value):
        if value is None:
            return None
        if isinstance(value, (float, int)):
            return np.full(n, float(value), dtype=np.float64)
        return np.asarray(value, dtype=np.float64)

    def _positions(mm_col: str, cdf_col: str) -> np.ndarray:
        out = np.empty(n, dtype=np.float64)
        for i in range(n):
            out[i] = percentile_position_from_cdf(
                res.loc[i, mm_col],
                np.array(res.loc[i, "cdf_pts"]),
                np.array(res.loc[i, cdf_col]),
            )
        return out / 100.0

    c24, c72 = _as_col(r24_mm), _as_col(r72_mm)
    if c24 is not None:
        res["_r24"] = c24
        res["pctl_r24"] = _positions("_r24", "r24_cdf")
    if c72 is not None:
        res["_r72"] = c72
        res["pctl_r72"] = _positions("_r72", "r72_cdf")

    avail = []
    if "pctl_r24" in res.columns:
        avail.append(res["pctl_r24"])
    if "pctl_r72" in res.columns:
        avail.append(res["pctl_r72"])
    res["pctl_effective"] = np.maximum.reduce(avail)
    res["severity"] = res["pctl_effective"].map(severity_for_percentile)
    res["priority"] = np.array([
        priority_for(s, c) for s, c in zip(res["severity"], res["susc_class"])
    ])
    return res


def value_at(pts, vals, p: float) -> float:
    """Inverse-CDF value: rainfall at percentile `p` (0..100) of a zone's CDF.

    Linear interpolation between stored CDF breakpoints - identical to the
    frontend so Python summaries and the live UI agree.
    """
    pts = np.asarray(pts, dtype=np.float64)
    vals = np.asarray(vals, dtype=np.float64)
    if p <= pts[0]:
        return float(vals[0])
    if p >= pts[-1]:
        return float(vals[-1])
    i = int(np.searchsorted(pts, p, side="right")) - 1
    i = min(max(i, 0), len(pts) - 2)
    t = (p - pts[i]) / (pts[i + 1] - pts[i])
    return float(vals[i] + t * (vals[i + 1] - vals[i]))


def preset_rainfall_for(meta_tbl: pd.DataFrame, preset: str) -> dict[str, dict]:
    """Per-zone rainfall values (R24 & R72) for a named scenario preset.

    Values are drawn from the zone's OWN historical distribution at the
    percentile given by RAIN_PRESETS, so one preset means different mm in
    different zones - exactly the zone-specific interpretation intended.
    """
    q = RAIN_PRESETS[preset]
    out = {}
    for zid, row in meta_tbl.iterrows():
        out[zid] = {
            "r24_mm": float(np.percentile(row["r24_daily"], q * 100)),
            "r72_mm": float(np.percentile(row["r72_daily"], q * 100)),
        }
    return out


def zone_meta_table() -> pd.DataFrame:
    """Single assembled table with regimes + susceptibility for all final zones.

    Index = zone id.  Columns:
      area_km2, n_cells, centroid_lon, centroid_lat,
      dem_elev_m, dem_slope_deg, dem_tri, rain_mean, rain_cv,
      susc_score, susc_class,
      r24_p50, r24_p75, r24_p90, r24_p95, r24_p99,
      r72_p50, r72_p75, r72_p90, r72_p95,
      r24_daily (array), r72_daily (array), r24_cdf (list), r72_cdf (list),
      cdf_pts (list), geology_class
    """
    cells = load_cells()
    _zids, _zi = zone_index(cells)

    zp = cells.groupby("zone_id", sort=True).agg(
        area_km2=("area_km2", "sum"),
        n_cells=("cell_id", "count"),
        centroid_lon=("centroid_lon", "mean"),
        centroid_lat=("centroid_lat", "mean"),
        dem_elev_m=("dem_elev_m", "mean"),
        dem_slope_deg=("dem_slope_deg", "mean"),
        dem_tri=("dem_tri", "mean"),
        rain_mean=("rain_mean", "mean"),
        rain_cv=("rain_cv", "mean"),
    )
    geo_cols = ["geo_ig", "geo_mt", "geo_pa", "geo_pb", "geo_sc", "geo_sm", "geo_ss", "geo_su"]
    gm = cells.groupby("zone_id", sort=True)[geo_cols].mean().idxmax(axis=1)

    daily, _dates, _files = zone_daily_arrays(cells)
    r72 = rolling_72(daily)

    meta = zp.assign(geology_class=gm.values)
    for feat in SUSCEPTIBILITY_WEIGHTS:
        x = meta[feat]
        lo, med, hi = x.quantile(0.10), x.median(), x.quantile(0.90)
        span = max(hi - lo, 1e-6)
        meta[feat + "_norm"] = ((x - med) / span).clip(0.0, 1.0)

    meta["susc_score"] = sum(
        w * meta[f"{feat}_norm"] for feat, w in SUSCEPTIBILITY_WEIGHTS.items()
    )
    meta["susc_class"] = meta["susc_score"].map(
        lambda s: next((name for name, cut in SUSCEPTIBILITY_BANDS.items() if s < cut), "HIGH")
    )

    q24 = regime_percentiles(daily, [50, 75, 90, 95, 99])
    q72 = regime_percentiles(r72, [50, 75, 90, 95])
    cdf24 = cdf_values(daily)
    cdf72 = cdf_values(r72)

    for col in ("r24_daily", "r72_daily", "r24_cdf", "r72_cdf", "cdf_pts"):
        meta[col] = None
    meta["cdf_pts"] = [CDF_POINTS.tolist()] * len(meta)

    for k, zid in enumerate(zp.index):
        meta.loc[zid, "r24_p50"] = q24[k, 0]
        meta.loc[zid, "r24_p75"] = q24[k, 1]
        meta.loc[zid, "r24_p90"] = q24[k, 2]
        meta.loc[zid, "r24_p95"] = q24[k, 3]
        meta.loc[zid, "r24_p99"] = q24[k, 4]
        meta.loc[zid, "r72_p50"] = q72[k, 0]
        meta.loc[zid, "r72_p75"] = q72[k, 1]
        meta.loc[zid, "r72_p90"] = q72[k, 2]
        meta.loc[zid, "r72_p95"] = q72[k, 3]
        meta.at[zid, "r24_daily"] = daily[k]
        meta.at[zid, "r72_daily"] = r72[k]
        meta.at[zid, "r24_cdf"] = [round(float(v), 3) for v in cdf24[k]]
        meta.at[zid, "r72_cdf"] = [round(float(v), 3) for v in cdf72[k]]

    meta["cdf_pts"] = [CDF_POINTS.tolist()] * len(meta)
    meta["geology_class"] = meta["geology_class"].astype(str)
    meta.attrs["n_days"] = int(daily.shape[1])
    return meta


CREDIBILITY_TEXT = {
    "banner": "SCENARIO-BASED DEMONSTRATION",
    "notice": (
        "Rainfall severity levels are derived from historical IMERG rainfall "
        "percentiles. They are NOT empirically validated landslide-trigger thresholds "
        "because dated landslide events were unavailable in the supplied inventory."
    ),
    "limitations": (
        "Prototype limitation: the supplied landslide inventory does not provide "
        "sufficient event dates to calibrate trigger thresholds. The levels shown are "
        "rainfall-severity categories relative to each zone's own 2018-2022 regime, "
        "combined with a terrain susceptibility index. They are a demonstration aid, "
        "not an operational forecast, and not a probability of landslide occurrence."
    ),
    "forbidden_wording": [
        "landslide probability = 95%",
        "landslide will occur",
        "validated threshold",
        "prediction accuracy",
    ],
    "phase2_status": [
        {"item": "A: Empirical threshold analysis",
         "status": "NOT POSSIBLE WITH SUPPLIED DATED EVENT DATA"},
        {"item": "B: Historical rainfall regime",
         "status": "COMPLETED"},
        {"item": "C: Scenario-based trigger demonstration",
         "status": "COMPLETED"},
        {"item": "D: Operational prediction",
         "status": "NOT IMPLEMENTED"},
    ],
}


def scenario_meta() -> dict:
    meta = json.loads(json.dumps({
        "severity_bands": SEVERITY_BANDS,
        "severity_order": SEVERITY_ORDER,
        "priority_matrix": {
            f"{s} x {c}": p for (s, c), p in PRIORITY_MATRIX.items()
        },
        "priority_order": PRIORITY_ORDER,
        "susceptibility": {
            "explanation": (
                "Composite demonstration index from zone-mean slope and TRI, "
                "robust-normalised 0..1 and binned LOW/MODERATE/HIGH. Not a "
                "landslide susceptibility map."
            ),
            "weights": SUSCEPTIBILITY_WEIGHTS,
            "bands": SUSCEPTIBILITY_BANDS,
        },
        "presets": RAIN_PRESETS,
        "rain_years": RAIN_YEARS,
        "n_days": None,
        "timeline": {
            "name": "Demonstration timeline (scenario simulation, NOT historical reconstruction)",
            "steps": [
                {"hour": 0,  "label": "Start - light rain",   "r24_mm": 50},
                {"hour": 6,  "label": "Rain intensifies",     "r24_mm": 90},
                {"hour": 12, "label": "Heavy rain continues", "r24_mm": 130},
                {"hour": 24, "label": "Storm peak",           "r24_mm": 180},
            ],
        },
        "data_note": (
            "Rainfall series: NASA GPM IMERG-Daily (0.1 deg), 2018-2022, cached "
            "locally; R72 = 3-day rolling sum of daily accumulations. Percentiles "
            "and CDFs are computed over zone-days, one value per zone per day."
        ),
        "credibility": CREDIBILITY_TEXT,
    }))
    meta["timeline"]["note"] = (
        "The timeline is a scenario simulation used to demonstrate how the "
        "zone-specific percentile engine reacts as rainfall increases. It is NOT a "
        "reconstruction of any historical event."
    )
    return meta