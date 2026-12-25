"""Measure real bias between historical NASA IMERG-Daily and Open-Meteo (ERA5).

Why this matters (Honesty rule):
- Our historical zone CDFs come from NASA GPM IMERG-Daily (satellite, Jun-Sep 2018-2022).
- Our live daily ingestion uses Open-Meteo (NWP/ERA5-backed).
- Comparing both on the SAME monsoon window (Jun-Sep 2022, 122 days) across 9
  spatially spread Arunachal zones quantifies bias directly instead of guessing.

Output:
    ml/artifacts/imerg_openmeteo_bias.json
"""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import numpy as np
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parents[1]
GEOJSON_PATH = REPO_ROOT / "frontend" / "public" / "data" / "scenario_zones.geojson"
IMERG_DIR = REPO_ROOT / "cache" / "imerg_daily_arunachal"
OUT_PATH = REPO_ROOT / "ml" / "artifacts" / "imerg_openmeteo_bias.json"

# Must match data/prep_state_data.py grid bounds
IMERG_LAT_START = 1160
IMERG_LON_START = 2710

START_DATE = "2022-06-01"
END_DATE = "2022-09-30"


def _select_spread_zones(features: list[dict], n: int = 9) -> list[dict]:
    """Pick n zones spread deterministically across longitude bands and elevations."""
    rows = []
    for f in features:
        p = f["properties"]
        rows.append(
            {
                "zone_id": p["zone_id"],
                "lat": float(p["centroid_lat"]),
                "lon": float(p["centroid_lon"]),
                "elev_m": float(p["dem_elev_m"]),
            }
        )
    df = pd.DataFrame(rows).sort_values("lon").reset_index(drop=True)
    idxs = np.linspace(0, len(df) - 1, n, dtype=int)
    return df.iloc[idxs].to_dict(orient="records")


def _load_imerg_series(lat: float, lon: float, start: str, end: str) -> pd.Series:
    # Detect actual grid index origin safely from cached array shape + AP bbox
    files = sorted(
        f for f in IMERG_DIR.glob("*.npy")
        if start.replace("-", "") <= f.stem <= end.replace("-", "")
    )
    if not files:
        raise FileNotFoundError(f"No IMERG files found between {start} and {end}")

    # Load repo constants directly to stay exact
    import sys
    sys.path.insert(0, str(REPO_ROOT))
    from data.prep_state_data import (
        IMERG_LAT_END,
        IMERG_LAT_START as LAT0,
        IMERG_LON_END,
        IMERG_LON_START as LON0,
    )

    li = round((lat + 89.95) / 0.1) - LAT0
    lj = round((lon + 179.95) / 0.1) - LON0
    li = max(0, min(li, IMERG_LAT_END - LAT0))
    lj = max(0, min(lj, IMERG_LON_END - LON0))

    dates, vals = [], []
    for f in files:
        arr = np.load(f)
        dates.append(f"{f.stem[:4]}-{f.stem[4:6]}-{f.stem[6:8]}")
        vals.append(float(arr[li, lj]))
    return pd.Series(vals, index=dates, name="imerg_mm")


def _fetch_open_meteo_archive(zones: list[dict], start: str, end: str) -> list[pd.Series]:
    url = "https://archive-api.open-meteo.com/v1/archive"
    params = {
        "latitude": ",".join(f"{z['lat']:.3f}" for z in zones),
        "longitude": ",".join(f"{z['lon']:.3f}" for z in zones),
        "start_date": start,
        "end_date": end,
        "daily": "precipitation_sum",
        "timezone": "Asia/Kolkata",
    }
    with httpx.Client(timeout=30.0) as client:
        resp = client.get(url, params=params)
        resp.raise_for_status()
        data = resp.json()
    entries = data if isinstance(data, list) else [data]
    out = []
    for entry in entries:
        d = entry["daily"]
        out.append(pd.Series(d["precipitation_sum"], index=d["time"], name="open_meteo_mm", dtype=float))
    return out


def main() -> None:
    gj = json.loads(GEOJSON_PATH.read_text(encoding="utf-8"))
    sample_zones = _select_spread_zones(gj["features"], n=9)
    era5_series_list = _fetch_open_meteo_archive(sample_zones, START_DATE, END_DATE)

    all_imerg, all_om = [], []
    per_zone = []

    for z, om_s in zip(sample_zones, era5_series_list):
        im_s = _load_imerg_series(z["lat"], z["lon"], START_DATE, END_DATE)
        df = pd.concat([im_s, om_s], axis=1).dropna()
        im = df["imerg_mm"].to_numpy()
        om = df["open_meteo_mm"].to_numpy()
        all_imerg.append(im)
        all_om.append(om)

        diff = om - im
        corr = float(np.corrcoef(im, om)[0, 1]) if im.std() > 0 and om.std() > 0 else 0.0
        per_zone.append(
            {
                "zone_id": z["zone_id"],
                "lat": round(z["lat"], 3),
                "lon": round(z["lon"], 3),
                "elev_m": round(z["elev_m"], 0),
                "n_days": int(len(df)),
                "imerg_mean_mm": round(float(im.mean()), 2),
                "open_meteo_mean_mm": round(float(om.mean()), 2),
                "mean_bias_mm_day": round(float(diff.mean()), 2),
                "pearson_r": round(corr, 3),
            }
        )

    im_all = np.concatenate(all_imerg)
    om_all = np.concatenate(all_om)
    diff_all = om_all - im_all
    mean_im = float(im_all.mean())
    mean_om = float(om_all.mean())
    ratio = mean_om / mean_im if mean_im > 0 else None

    result = {
        "window": f"{START_DATE} to {END_DATE} (monsoon holdout check)",
        "baseline_source": "NASA GPM IMERG-Daily V07B (satellite, 0.1 deg)",
        "live_source": "Open-Meteo Historical Archive / ERA5 (reanalysis backing live API)",
        "sample_zones": len(sample_zones),
        "total_zone_days": int(len(im_all)),
        "overall": {
            "imerg_mean_mm_day": round(mean_im, 2),
            "open_meteo_mean_mm_day": round(mean_om, 2),
            "mean_bias_mm_day": round(float(diff_all.mean()), 2),
            "rmse_mm_day": round(float(np.sqrt(np.mean(diff_all ** 2))), 2),
            "ratio_open_meteo_to_imerg": round(ratio, 3) if ratio is not None else None,
            "pearson_r": round(float(np.corrcoef(im_all, om_all)[0, 1]), 3),
            "imerg_p90_mm": round(float(np.percentile(im_all, 90)), 2),
            "open_meteo_p90_mm": round(float(np.percentile(om_all, 90)), 2),
            "imerg_p95_mm": round(float(np.percentile(im_all, 95)), 2),
            "open_meteo_p95_mm": round(float(np.percentile(om_all, 95)), 2),
        },
        "per_zone": per_zone,
        "interpretation": (
            f"Over {len(im_all)} monsoon zone-days, Open-Meteo (ERA5) averages "
            f"{mean_om:.2f} mm/day vs NASA IMERG's {mean_im:.2f} mm/day "
            f"(bias {diff_all.mean():+.2f} mm/day, ratio {ratio:.2f}x, r={np.corrcoef(im_all, om_all)[0, 1]:.2f}). "
            "Because the two sources differ in magnitude, raw Open-Meteo millimeters "
            "should NOT be treated as interchangeable with IMERG CDF percentiles without bias correction."
        ),
    }

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    OUT_PATH.write_text(json.dumps(result, indent=2), encoding="utf-8")
    print(json.dumps(result["overall"], indent=2))
    print(result["interpretation"])


if __name__ == "__main__":
    main()
