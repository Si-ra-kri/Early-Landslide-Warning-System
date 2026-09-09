"""District-oriented risk summaries built from authoritative boundaries."""
from __future__ import annotations

import numpy as np
import pandas as pd
from shapely.geometry import Point

from config import GRID_LATS, GRID_LONS
from data.boundaries_fetcher import get_boundaries


class ZoneAnalyzer:
    """Classify districts from historical landslide density.

    A boundary file is preferred; in its absence this remains useful for a
    labelled offline demo through the state-bbox fallback.
    """
    def __init__(self, boundaries=None):
        self.boundaries = boundaries if boundaries is not None else get_boundaries()

    def classify_zones_by_risk(self, inventory: pd.DataFrame | None = None) -> pd.DataFrame:
        inventory = inventory if inventory is not None else pd.DataFrame()
        events = []
        for _, event in inventory.iterrows():
            lat = event.get("latitude", event.get("grid_lat"))
            lon = event.get("longitude", event.get("grid_lon"))
            if pd.notna(lat) and pd.notna(lon):
                events.append(Point(float(lon), float(lat)))
        years = max(int(inventory["year"].nunique()) if "year" in inventory else 1, 1)
        metric = self.boundaries.to_crs("EPSG:6933")
        rows = []
        for index, district in self.boundaries.iterrows():
            count = sum(district.geometry.covers(point) for point in events)
            area_km2 = max(float(metric.loc[index].geometry.area) / 1_000_000, 1.0)
            rate = count / years
            density = count / area_km2 * 1000
            rows.append({"zone_id": f"district_{index}", "district": district.district,
                         "state": district.state, "event_count": count, "events_per_year": rate,
                         "events_per_1000_km2": density, "geometry": district.geometry})
        result = pd.DataFrame(rows)
        if result.empty:
            return result
        q1, q2 = result.events_per_1000_km2.quantile([0.50, 0.85])
        if result["event_count"].sum() == 0:
            result["risk_level"] = "LOW"
        else:
            result["risk_level"] = np.select(
                [result.events_per_1000_km2 >= q2, result.events_per_1000_km2 >= q1],
                ["HIGH", "MEDIUM"], default="LOW")
        return result

    def aggregate_grid(self, grid: np.ndarray, zones: pd.DataFrame | None = None) -> pd.DataFrame:
        """Mean/max a south-to-north [lat, lon] grid within each district."""
        zones = self.classify_zones_by_risk() if zones is None else zones
        lon_mesh, lat_mesh = np.meshgrid(GRID_LONS, GRID_LATS)
        points = [Point(lon, lat) for lon, lat in zip(lon_mesh.ravel(), lat_mesh.ravel())]
        values = grid.ravel()
        rows = []
        for _, zone in zones.iterrows():
            selected = np.array([zone.geometry.covers(point) for point in points])
            zone_values = values[selected]
            rows.append({"zone_id": zone.zone_id, "district": zone.district, "state": zone.state,
                         "mean_hazard": float(np.nanmean(zone_values)) if len(zone_values) else 0.0,
                         "max_hazard": float(np.nanmax(zone_values)) if len(zone_values) else 0.0})
        return pd.DataFrame(rows)
