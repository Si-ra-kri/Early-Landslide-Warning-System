"""District-boundary loading with a safe prototype fallback.

Use a supplied ``data_files/nein_districts.geojson`` in production.  This
module deliberately does not fetch OSM during normal runs: downloading an
authoritative boundary file is more reproducible and avoids hidden network
work in the alert pipeline.
"""
from __future__ import annotations

import logging
from pathlib import Path

import geopandas as gpd
from shapely.geometry import box

from config import BOUNDARIES_PATH
from zones.state_boundaries import STATE_BBOXES

log = logging.getLogger(__name__)


def load_nein_districts(path: Path = BOUNDARIES_PATH) -> gpd.GeoDataFrame:
    """Load district GeoJSON and normalize its state/district columns.

    Raises FileNotFoundError rather than silently substituting approximate
    geometries; callers may explicitly choose :func:`prototype_boundaries`.
    """
    if not path.exists():
        raise FileNotFoundError(f"District boundary file not found: {path}")
    frame = gpd.read_file(path).to_crs("EPSG:4326")
    aliases = {"district": ("district", "DISTRICT", "NAME_2", "name"),
               "state": ("state", "STATE", "NAME_1", "state_name")}
    for target, candidates in aliases.items():
        if target not in frame.columns:
            source = next((c for c in candidates if c in frame.columns), None)
            if source:
                frame = frame.rename(columns={source: target})
    if "district" not in frame.columns:
        frame["district"] = [f"District {i + 1}" for i in range(len(frame))]
    if "state" not in frame.columns:
        frame["state"] = "Unknown"
    return frame[["district", "state", "geometry"]].dropna(subset=["geometry"])


def prototype_boundaries() -> gpd.GeoDataFrame:
    """One explicitly labelled bbox polygon per state for offline demos."""
    rows = [
        {"district": f"{state} (prototype)", "state": state,
         "geometry": box(west, south, east, north)}
        for state, (south, north, west, east) in STATE_BBOXES.items()
    ]
    log.warning("Using approximate state-bbox boundaries; provide district GeoJSON for operational use.")
    return gpd.GeoDataFrame(rows, crs="EPSG:4326")


def get_boundaries(allow_prototype: bool = True) -> gpd.GeoDataFrame:
    """Load authoritative boundaries, or an explicitly labelled demo fallback."""
    try:
        return load_nein_districts()
    except FileNotFoundError:
        if not allow_prototype:
            raise
        return prototype_boundaries()
