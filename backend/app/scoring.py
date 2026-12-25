"""Pure deterministic rainfall percentile scoring and season checks.

Mirrors the original scenario_engine.py semantics so offline and API scores match.
Scores are rainfall-severity categories relative to each zone's 2018-2022
June-September NASA IMERG distribution — NOT calibrated landslide probabilities.
"""

from __future__ import annotations

from datetime import date, datetime, timezone
from typing import Sequence

SEVERITY_BANDS: dict[str, dict] = {
    "NORMAL": {"min_pctl": 0.00, "max_pctl": 0.75, "color": "#2e7d32"},
    "WATCH": {"min_pctl": 0.75, "max_pctl": 0.90, "color": "#f9a825"},
    "WARNING": {"min_pctl": 0.90, "max_pctl": 0.95, "color": "#ef6c00"},
    "HIGH": {"min_pctl": 0.95, "max_pctl": 1.0001, "color": "#c62828"},
}
SEVERITY_ORDER = ["NORMAL", "WATCH", "WARNING", "HIGH"]
PRIORITY_ORDER = ["NORMAL", "WATCH", "WARNING", "HIGH"]

PRIORITY_MATRIX: dict[tuple[str, str], str] = {
    ("NORMAL", "LOW"): "NORMAL",
    ("NORMAL", "MODERATE"): "NORMAL",
    ("NORMAL", "HIGH"): "WATCH",
    ("WATCH", "LOW"): "WATCH",
    ("WATCH", "MODERATE"): "WATCH",
    ("WATCH", "HIGH"): "WARNING",
    ("WARNING", "LOW"): "WARNING",
    ("WARNING", "MODERATE"): "WARNING",
    ("WARNING", "HIGH"): "HIGH",
    ("HIGH", "LOW"): "HIGH",
    ("HIGH", "MODERATE"): "HIGH",
    ("HIGH", "HIGH"): "HIGH",
}

RAIN_PRESETS: dict[str, float] = {
    "NORMAL": 0.50,
    "HEAVY": 0.75,
    "VERY_HEAVY": 0.90,
    "EXTREME": 0.95,
}

# Monsoon months covered by the historical NASA IMERG CDFs (2018-2022).
MONSOON_MONTHS = {6, 7, 8, 9}


def value_at_percentile(pts: Sequence[float], vals: Sequence[float], p_0_100: float) -> float:
    """Inverse CDF lookup with linear interpolation across stored breakpoints."""
    if not pts or not vals or len(pts) != len(vals):
        raise ValueError("CDF points and values must be non-empty and equal length")
    if p_0_100 <= pts[0]:
        return float(vals[0])
    if p_0_100 >= pts[-1]:
        return float(vals[-1])
    for i in range(len(pts) - 1):
        if pts[i] <= p_0_100 <= pts[i + 1]:
            denom = pts[i + 1] - pts[i]
            if denom <= 0:
                return float(vals[i])
            t = (p_0_100 - pts[i]) / denom
            return float(vals[i] + t * (vals[i + 1] - vals[i]))
    return float(vals[-1])


def percentile_position(value: float, pts: Sequence[float], vals: Sequence[float]) -> float:
    """Return clamped percentile position (1..99) of `value` inside a zone's CDF."""
    if not pts or not vals or len(pts) != len(vals):
        raise ValueError("CDF points and values must be non-empty and equal length")
    if value <= vals[0]:
        return float(pts[0])
    if value >= vals[-1]:
        return float(pts[-1])
    for i in range(len(vals) - 1):
        if vals[i] <= value <= vals[i + 1]:
            denom = vals[i + 1] - vals[i]
            frac = (value - vals[i]) / denom if denom > 0 else 0.0
            return float(pts[i] + frac * (pts[i + 1] - pts[i]))
    return float(pts[-1])


def severity_for_percentile(pctl_0_100: float) -> str:
    """Map a 0..100 percentile to NORMAL/WATCH/WARNING/HIGH."""
    frac = pctl_0_100 / 100.0
    if frac >= 0.95:
        return "HIGH"
    if frac >= 0.90:
        return "WARNING"
    if frac >= 0.75:
        return "WATCH"
    return "NORMAL"


def priority_for(severity: str, susc_class: str) -> str:
    """Combine rainfall severity and susceptibility band via the demo matrix."""
    sev = severity.upper()
    susc = susc_class.upper()
    return PRIORITY_MATRIX.get((sev, susc), sev)


def get_season_status(target_date: date | datetime | str | None = None) -> dict:
    """Report whether target_date falls inside the Jun-Sep monsoon baseline."""
    if target_date is None:
        d = datetime.now(timezone.utc).date()
    elif isinstance(target_date, datetime):
        d = target_date.date()
    elif isinstance(target_date, date):
        d = target_date
    else:
        d = date.fromisoformat(str(target_date)[:10])

    in_monsoon = d.month in MONSOON_MONTHS
    return {
        "date": d.isoformat(),
        "in_monsoon": in_monsoon,
        "status": "monsoon" if in_monsoon else "off_season",
        "baseline_months": "June–September (2018–2022)",
        "notice": (
            "Inside the June–September monsoon season covered by the historical baseline."
            if in_monsoon
            else (
                "Off-season notice: historical rainfall baselines only cover June–September "
                "(2018–2022). Dry-season rainfall levels typically sit near NORMAL and "
                "monsoon-calibrated percentile bands may not apply."
            )
        ),
    }


def score_zone_rainfall(
    r24_mm: float,
    r72_mm: float,
    cdf_pts: Sequence[float],
    r24_cdf: Sequence[float],
    r72_cdf: Sequence[float],
    susc_class: str,
) -> dict:
    """Compute percentile positions, rainfall severity, and priority for one zone."""
    safe_r24 = max(0.0, float(r24_mm))
    safe_r72 = max(0.0, float(r72_mm))
    p24 = percentile_position(safe_r24, cdf_pts, r24_cdf)
    p72 = percentile_position(safe_r72, cdf_pts, r72_cdf)
    peff = max(p24, p72)
    sev = severity_for_percentile(peff)
    prio = priority_for(sev, susc_class)
    return {
        "r24_mm": round(safe_r24, 2),
        "r72_mm": round(safe_r72, 2),
        "pctl_r24": round(p24, 1),
        "pctl_r72": round(p72, 1),
        "pctl_effective": round(peff, 1),
        "rainfall_severity": sev,
        "susc_class": susc_class,
        "priority": prio,
    }
