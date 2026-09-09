"""Portable zone-alert map and standalone HTML summary artifacts."""
from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd

from config import OUTPUT_DIR

COLORS = {"GREEN": "#22c55e", "YELLOW": "#eab308", "ORANGE": "#f97316",
          "RED": "#ef4444", "DARK_RED": "#7f1d1d", "NONE": "#22c55e",
          "WATCH": "#eab308", "WARNING": "#ef4444"}


def create_zone_hazard_map(alerts: pd.DataFrame, summary: pd.DataFrame) -> folium.Map:
    """Create a map from the pipeline's rectangular zone definitions."""
    alert_columns = [c for c in ("zone_id", "alert_level_name", "alert_level", "alert_score", "max_prob", "message") if c in alerts]
    merged = summary.merge(alerts[alert_columns], on="zone_id", how="left")
    level_column = "alert_level_name" if "alert_level_name" in merged else "alert_level"
    m = folium.Map(location=[24.5, 92.0], zoom_start=6, tiles="OpenStreetMap")
    for _, row in merged.iterrows():
        try:
            lat_values = str(row.lat_range).replace("°N", "").split("–")
            lon_values = str(row.lon_range).replace("°E", "").split("–")
            south, north = map(float, lat_values)
            west, east = map(float, lon_values)
        except ValueError:
            continue
        level = row.get(level_column, "GREEN")
        color = COLORS.get(level, "#6b7280")
        popup = (f"<b>{row.zone_id}</b><br>State: {row.state}<br>"
                 f"Alert: {level}<br>Max hazard: {float(row.get('max_prob', 0) or 0):.2f}")
        folium.Rectangle([[south, west], [north, east]], color=color, fill=True,
                         fill_opacity=.50, weight=1, popup=popup).add_to(m)
    return m


def save_zone_artifacts(alerts: pd.DataFrame, summary: pd.DataFrame) -> tuple[Path, Path]:
    map_path = OUTPUT_DIR / "zone_hazard_map.html"
    report_path = OUTPUT_DIR / "zone_summary_report.html"
    create_zone_hazard_map(alerts, summary).save(map_path)
    table = alerts.to_html(index=False, classes="alerts", border=0)
    report_path.write_text(
        "<html><head><title>NE India Landslide Alert Summary</title>"
        "<style>body{font-family:Arial;margin:2rem}.alerts{border-collapse:collapse;width:100%}"
        ".alerts th,.alerts td{padding:.6rem;border-bottom:1px solid #ddd;text-align:left}</style>"
        "</head><body><h1>NE India Landslide Early Warning Summary</h1>"
        "<p>Screening output; operational decisions require authority review.</p>" + table + "</body></html>",
        encoding="utf-8")
    return map_path, report_path
