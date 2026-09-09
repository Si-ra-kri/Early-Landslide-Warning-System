"""Portable zone-alert map and standalone HTML summary artifacts."""
from __future__ import annotations

from pathlib import Path

import folium
import pandas as pd

from config import OUTPUT_DIR

COLORS = {"GREEN": "#22c55e", "YELLOW": "#eab308", "ORANGE": "#f97316",
          "RED": "#ef4444", "DARK_RED": "#7f1d1d", "NONE": "#22c55e",
          "WATCH": "#eab308", "WARNING": "#ef4444"}

ZONE_OUT_DIR = OUTPUT_DIR / "zoning"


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


# ── Spatial zoning map (LEVEL 3 zones) ──────────────────────────────────────

_ZONE_PALETTE = ["#8dd3c7", "#ffffb3", "#bebada", "#fb8072", "#80b1d3", "#fdb462",
                 "#b3de69", "#fccde5", "#d9d9d9", "#bc80bd", "#ccebc5", "#ffed6f",
                 "#1f78b4", "#33a02c", "#e31a1c", "#ff7f00", "#6a3d9a", "#a6cee3",
                 "#b2df8a", "#fb9a99"]


def create_state_zone_map(zones_gdf, grid=None) -> Path:
    """Colour-coded interactive map of the contiguous zones (folium).

    Zone colour is a deterministic categorical palette keyed by zone_id.
    Popups carry zone id, area, cell count and the aggregate zone features.
    """
    g = zones_gdf.to_crs("EPSG:4326")
    lat0, lon0 = float(g["centroid_lat"].mean()), float(g["centroid_lon"].mean())
    m = folium.Map(location=[lat0, lon0], zoom_start=8, tiles="OpenStreetMap",
                   control_scale=True)

    colors = {zid: _ZONE_PALETTE[i % len(_ZONE_PALETTE)]
              for i, zid in enumerate(sorted(g["zone_id"].unique()))}

    feature_cols = [c for c in g.columns if c.startswith(("dem_", "rain_"))]
    for _, row in g.iterrows():
        popup_fields = [
            (f"<b>{row['zone_id']}</b>", ""),
            ("Cells", f"{int(row['n_cells'])}"),
            ("Area", f"{float(row['area_km2']):.1f} km²"),
            ("% of state", f"{float(row['area_pct_state']):.2f}%"),
        ]
        for c in feature_cols[:8]:
            popup_fields.append((c, f"{float(row[c]):.1f}"))
        html = "".join(f"<tr><td>{k}</td><td><b>{v}</b></td></tr>" for k, v in popup_fields)
        popup = folium.Popup(f"<table>{html}</table>", max_width=300)
        folium.GeoJson(
            {"type": "Feature",
             "properties": {"zone_id": row["zone_id"]},
             "geometry": row.geometry.__geo_interface__ if hasattr(row.geometry, "__geo_interface__") else row.geometry},
            style_function=lambda r, c=colors[row["zone_id"]]: {
                "fillColor": c, "color": "#333", "weight": 0.6,
                "fillOpacity": 0.55},
            popup=popup,
        ).add_to(m)

    m.fit_bounds([[
        float(g.total_bounds[1]), float(g.total_bounds[0])
    ], [
        float(g.total_bounds[3]), float(g.total_bounds[2])
    ]])

    ZONE_OUT_DIR.mkdir(parents=True, exist_ok=True)
    map_path = ZONE_OUT_DIR / "zone_map.html"
    m.save(map_path)
    return map_path
