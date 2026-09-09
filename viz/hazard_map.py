"""
Hazard map visualization — Folium interactive choropleth.

Produces:
  - Interactive HTML map with district-level hazard coloring
  - NSEDR/GLC event dot overlay
  - IMERG rainfall heatmap layer
  - Station location markers (if Atlas Bharat provided)
  - Exportable GeoJSON
"""

from __future__ import annotations

import logging
from pathlib import Path

import folium
import numpy as np
import pandas as pd
from folium.plugins import HeatMap, MarkerCluster

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import (
    BBOX, GRID_LATS, GRID_LONS, GRID_N_LAT, GRID_N_LON,
    HAZARD_LEVELS, OUTPUT_DIR
)

log = logging.getLogger(__name__)

MAP_HTML_PATH    = OUTPUT_DIR / "hazard_map.html"
GEOJSON_PATH     = OUTPUT_DIR / "hazard_map.geojson"


# ─── Hazard classification ────────────────────────────────────────────────────

def classify_hazard(proba: np.ndarray) -> np.ndarray:
    """
    Map probability [0,1] → hazard level [1–5].

    Returns integer array same shape as proba.
    """
    levels = np.ones_like(proba, dtype=int)
    for level, (lo, hi) in HAZARD_LEVELS.items():
        levels[proba >= lo] = level
    return levels


HAZARD_COLOURS = {
    1: "#22c55e",   # Very Low — green
    2: "#84cc16",   # Low — lime
    3: "#f59e0b",   # Moderate — amber
    4: "#ef4444",   # High — red
    5: "#7c3aed",   # Very High — purple
}
HAZARD_LABELS = {
    1: "Very Low",
    2: "Low",
    3: "Moderate",
    4: "High",
    5: "Very High",
}


# ─── Build GeoJSON grid ──────────────────────────────────────────────────────

def build_geojson(
    proba_grid: np.ndarray,
    date_str: str,
    rain_grid: np.ndarray | None = None,
) -> dict:
    """
    Build a GeoJSON FeatureCollection from the 80×80 hazard probability grid.
    Each cell = one GeoJSON Polygon feature.

    Args:
        proba_grid: [80, 80] P(landslide).
        date_str:   "YYYYMMDD" — used in feature properties.
        rain_grid:  [80, 80] daily rainfall mm (optional).
    """
    half = 0.05   # half of 0.1° cell
    features = []
    hazard_grid = classify_hazard(proba_grid)

    for ilat, lat in enumerate(GRID_LATS):
        for ilon, lon in enumerate(GRID_LONS):
            p    = float(proba_grid[ilat, ilon])
            lvl  = int(hazard_grid[ilat, ilon])
            rain = float(rain_grid[ilat, ilon]) if rain_grid is not None else None
            coords = [
                [lon - half, lat - half],
                [lon + half, lat - half],
                [lon + half, lat + half],
                [lon - half, lat + half],
                [lon - half, lat - half],
            ]
            props = {
                "lat": lat, "lon": lon,
                "hazard_prob": round(p, 4),
                "hazard_level": lvl,
                "hazard_label": HAZARD_LABELS[lvl],
                "date": date_str,
            }
            if rain is not None:
                props["daily_rain_mm"] = round(rain, 1)

            features.append({
                "type": "Feature",
                "geometry": {"type": "Polygon", "coordinates": [coords]},
                "properties": props,
            })

    return {"type": "FeatureCollection", "features": features}


# ─── Folium Map ──────────────────────────────────────────────────────────────

def create_hazard_map(
    proba_grid: np.ndarray,
    date_str: str,
    rain_grid: np.ndarray | None = None,
    inventory_df: pd.DataFrame | None = None,
    atlas_stations_df: pd.DataFrame | None = None,
    save: bool = True,
) -> folium.Map:
    """
    Create an interactive Folium map showing hazard levels + overlays.

    Args:
        proba_grid:       [80, 80] P(landslide).
        date_str:         Target date string for title.
        rain_grid:        [80, 80] daily rainfall mm for tooltip.
        inventory_df:     Landslide events to plot as red dots.
        atlas_stations_df: Station locations to plot as blue markers.
        save:             Write HTML to outputs/.

    Returns:
        folium.Map object.
    """
    centre_lat = (BBOX["south"] + BBOX["north"]) / 2
    centre_lon = (BBOX["west"]  + BBOX["east"])  / 2

    m = folium.Map(
        location=[centre_lat, centre_lon],
        zoom_start=7,
        tiles="CartoDB positron",
        control_scale=True,
    )

    hazard_grid = classify_hazard(proba_grid)

    # ── Hazard grid layer ────────────────────────────────────────────────────
    half = 0.05
    for ilat, lat in enumerate(GRID_LATS):
        for ilon, lon in enumerate(GRID_LONS):
            lvl   = int(hazard_grid[ilat, ilon])
            p     = float(proba_grid[ilat, ilon])
            color = HAZARD_COLOURS[lvl]
            rain_str = (f", Rain: {rain_grid[ilat,ilon]:.1f} mm"
                        if rain_grid is not None else "")
            tooltip = (
                f"<b>{HAZARD_LABELS[lvl]}</b><br>"
                f"P(landslide): {p:.3f}{rain_str}<br>"
                f"({lat:.2f}°N, {lon:.2f}°E)"
            )
            folium.Rectangle(
                bounds=[[lat - half, lon - half], [lat + half, lon + half]],
                color=None,
                fill=True,
                fill_color=color,
                fill_opacity=0.55,
                tooltip=tooltip,
            ).add_to(m)

    # ── IMERG rainfall heatmap ────────────────────────────────────────────────
    if rain_grid is not None:
        heat_data = [
            [GRID_LATS[i], GRID_LONS[j], float(rain_grid[i, j])]
            for i in range(GRID_N_LAT)
            for j in range(GRID_N_LON)
            if rain_grid[i, j] > 5.0   # only non-trivial rainfall
        ]
        if heat_data:
            rain_layer = folium.FeatureGroup(name="IMERG Rainfall Heatmap", show=False)
            HeatMap(heat_data, radius=15, blur=20, max_zoom=10).add_to(rain_layer)
            rain_layer.add_to(m)

    # ── Landslide event markers ───────────────────────────────────────────────
    if inventory_df is not None and len(inventory_df) > 0:
        event_layer   = folium.FeatureGroup(name="Landslide Events")
        event_cluster = MarkerCluster().add_to(event_layer)
        for _, ev in inventory_df.iterrows():
            folium.CircleMarker(
                location=[ev["grid_lat"], ev["grid_lon"]],
                radius=6,
                color="#dc2626",
                fill=True,
                fill_color="#dc2626",
                fill_opacity=0.8,
                tooltip=(
                    f"<b>Landslide Event</b><br>"
                    f"Date: {ev['date']}<br>"
                    f"Source: {ev.get('source', '—')}"
                ),
            ).add_to(event_cluster)
        event_layer.add_to(m)

    # ── Atlas Bharat station markers ─────────────────────────────────────────
    if atlas_stations_df is not None and len(atlas_stations_df) > 0:
        st_layer = folium.FeatureGroup(name="AWS Stations (Atlas Bharat)", show=False)
        for _, st in atlas_stations_df.drop_duplicates(["latitude","longitude"]).iterrows():
            folium.Marker(
                location=[st["latitude"], st["longitude"]],
                icon=folium.Icon(color="blue", icon="cloud", prefix="fa"),
                tooltip=f"AWS Station: {st.get('name', '—')}",
            ).add_to(st_layer)
        st_layer.add_to(m)

    # ── Legend ────────────────────────────────────────────────────────────────
    legend_html = f"""
    <div style="position:fixed; bottom:30px; left:30px; z-index:1000;
                background:white; padding:12px; border-radius:8px;
                border:1px solid #ccc; font-size:13px; line-height:1.8;">
    <b>🏔️ Landslide Hazard</b><br>
    <b>Date: {date_str}</b><br>
    """
    for lvl, label in HAZARD_LABELS.items():
        c = HAZARD_COLOURS[lvl]
        legend_html += (
            f'<span style="background:{c};width:14px;height:14px;'
            f'display:inline-block;border-radius:2px;margin-right:6px;"></span>'
            f'Level {lvl}: {label}<br>'
        )
    legend_html += "</div>"
    m.get_root().html.add_child(folium.Element(legend_html))

    folium.LayerControl(collapsed=False).add_to(m)

    if save:
        m.save(str(MAP_HTML_PATH))
        log.info(f"Hazard map saved → {MAP_HTML_PATH}")

    return m


def save_geojson(geojson: dict) -> None:
    """Save GeoJSON to disk."""
    import json
    with open(GEOJSON_PATH, "w") as f:
        json.dump(geojson, f)
    log.info(f"GeoJSON saved → {GEOJSON_PATH}")
