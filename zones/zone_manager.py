"""
ZoneManager — implements the hierarchical Zone → Semi-Zone workflow.

WORKFLOW:
  1. define_zones()
       → assigns each IMERG grid cell (lat_idx, lon_idx) to a (state, zone_id)
       → total ~40–48 zones across 8 NE states

  2. compute_zone_thresholds(historical_grids, inventory)
       → for each zone: fit EA threshold from historical events in that zone
       → threshold = (T_api7, T_rain1) that separates events from non-events

  3. check_zone_anomaly(current_grids)
       → for each zone: compute current API-7 and R1
       → classify zone as NORMAL / ANOMALOUS / EXTREME

  4. flag_zones(anomaly_result)
       → zones where rainfall exceeds threshold → FLAGGED

  5. get_semi_zones(zone_id)
       → subdivide flagged zone into 4×4 grid blocks (semi-zones)
       → returns list of semi-zone cell indices

  6. run_semi_zone_susceptibility(semi_zone, terrain_feats)
       → static susceptibility score per semi-zone
       → slope, TWI, prev LS density

  7. run_trigger(semi_zone, rain_feats, dates, model)
       → ML model (RF or TabNet) inference on semi-zone cells
       → aggregate P(landslide) to semi-zone level → WARNING / NO WARNING

  8. compile_warnings()
       → structured alert output per (state, zone, semi-zone)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import GRID_LATS, GRID_LONS, GRID_N_LAT, GRID_N_LON, GRID_RES_DEG
from zones.state_boundaries import STATE_BBOXES, STATE_ZONE_GRID, SEMI_ZONE_BLOCK

log = logging.getLogger(__name__)

# ─── Data Classes ─────────────────────────────────────────────────────────────

@dataclass
class Zone:
    """A geographic sub-region within one NE state."""
    zone_id:     str             # e.g. "Assam_Z1"
    state:       str             # e.g. "Assam"
    strip_row:   int             # 0-indexed row within state grid
    strip_col:   int             # 0-indexed col within state grid
    lat_indices: tuple[int, int] # (start, end) in GRID_LATS
    lon_indices: tuple[int, int] # (start, end) in GRID_LONS
    cell_mask:   np.ndarray      # bool [80, 80], True where cell belongs to this zone
    T_api7:      float = 0.0     # fitted EA threshold — API-7 (mm)
    T_rain1:     float = 0.0     # fitted EA threshold — event rain (mm)
    threshold_fitted: bool = False


@dataclass
class SemiZone:
    """A 4×4 grid block within a flagged Zone."""
    semi_zone_id:  str
    zone_id:       str
    lat_start_idx: int
    lon_start_idx: int
    lat_end_idx:   int
    lon_end_idx:   int
    cell_mask:     np.ndarray    # bool [80, 80]


@dataclass
class ZoneAlert:
    """Alert output for one Zone or SemiZone."""
    zone_id:         str
    state:           str
    alert_level:     str         # "NONE" / "WATCH" / "WARNING"
    max_prob:        float = 0.0
    mean_prob:       float = 0.0
    flagged_cells:   int   = 0
    api7_zone_mean:  float = 0.0
    rain1_zone_mean: float = 0.0
    threshold_exceeded: bool = False
    semi_zone_alerts: list = field(default_factory=list)


# ─── ZoneManager ──────────────────────────────────────────────────────────────

class ZoneManager:
    """
    Manages the full hierarchical Zone → Semi-Zone screening pipeline.
    """

    def __init__(self):
        self.zones: dict[str, Zone] = {}     # zone_id → Zone
        self._zone_grid: np.ndarray | None = None  # [80, 80] string zone_id per cell
        log.info("ZoneManager initialised")

    # ── Step 1: Define Zones ─────────────────────────────────────────────────

    def define_zones(self) -> dict[str, Zone]:
        """
        Assign each IMERG 0.1° grid cell to a (state, zone_id).

        Each NE state is subdivided into a regular N_lat × N_lon strip grid,
        producing 5–6 zones per state (~40–48 total).

        Returns:
            dict of zone_id → Zone objects
        """
        self.zones = {}
        self._zone_grid = np.full((GRID_N_LAT, GRID_N_LON), "", dtype=object)

        for state, (s_lat, n_lat, w_lon, e_lon) in STATE_BBOXES.items():
            n_lat_strips, n_lon_strips = STATE_ZONE_GRID[state]

            # Clip to study grid bounds
            s_lat = max(s_lat, GRID_LATS[0])
            n_lat = min(n_lat, GRID_LATS[-1])
            w_lon = max(w_lon, GRID_LONS[0])
            e_lon = min(e_lon, GRID_LONS[-1])

            # Grid index ranges for this state
            lat_start = int(np.argmin(np.abs(GRID_LATS - s_lat)))
            lat_end   = int(np.argmin(np.abs(GRID_LATS - n_lat)))
            lon_start = int(np.argmin(np.abs(GRID_LONS - w_lon)))
            lon_end   = int(np.argmin(np.abs(GRID_LONS - e_lon)))

            if lat_end <= lat_start or lon_end <= lon_start:
                log.warning(f"State {state} has zero-size grid — skipping")
                continue

            # Divide state extent into strips
            lat_edges = np.linspace(lat_start, lat_end, n_lat_strips + 1, dtype=int)
            lon_edges = np.linspace(lon_start, lon_end, n_lon_strips + 1, dtype=int)

            zone_num = 1
            for ri in range(n_lat_strips):
                for ci in range(n_lon_strips):
                    la0, la1 = int(lat_edges[ri]),  int(lat_edges[ri + 1])
                    lo0, lo1 = int(lon_edges[ci]),  int(lon_edges[ci + 1])

                    mask = np.zeros((GRID_N_LAT, GRID_N_LON), dtype=bool)
                    mask[la0:la1, lo0:lo1] = True

                    zone_id = f"{state}_Z{zone_num}"
                    zone = Zone(
                        zone_id     = zone_id,
                        state       = state,
                        strip_row   = ri,
                        strip_col   = ci,
                        lat_indices = (la0, la1),
                        lon_indices = (lo0, lo1),
                        cell_mask   = mask,
                    )
                    self.zones[zone_id] = zone
                    self._zone_grid[mask] = zone_id
                    zone_num += 1

        log.info(
            f"Zones defined: {len(self.zones)} total across "
            f"{len(STATE_BBOXES)} states"
        )
        return self.zones

    def get_zone_for_cell(self, lat_idx: int, lon_idx: int) -> str | None:
        """Return zone_id for a given grid cell index."""
        if self._zone_grid is None:
            raise RuntimeError("Call define_zones() first.")
        zid = self._zone_grid[lat_idx, lon_idx]
        return zid if zid else None

    # ── Step 2: Compute Zone Thresholds ──────────────────────────────────────

    def compute_zone_thresholds(
        self,
        api7_stack: np.ndarray,
        rain1_stack: np.ndarray,
        dates: list[str],
        inventory: pd.DataFrame,
        percentile: int = 10,
    ) -> None:
        """
        Fit zone-specific EA rainfall thresholds from historical landslide events.

        For each zone, extracts (API-7, R1) at event (lat, lon, date) positions
        and fits lower-bound thresholds at the given percentile.

        Args:
            api7_stack:  [T, 80, 80] API-7 values.
            rain1_stack: [T, 80, 80] daily rainfall (R1).
            dates:       sorted list of "YYYYMMDD".
            inventory:   DataFrame with columns grid_lat, grid_lon, date.
            percentile:  lower percentile for conservative threshold.
        """
        date_idx = {d: i for i, d in enumerate(dates)}

        for zone_id, zone in self.zones.items():
            event_api7  = []
            event_rain1 = []

            # Filter inventory to events inside this zone
            for _, ev in inventory.iterrows():
                ds = ev["date"].strftime("%Y%m%d") if hasattr(ev["date"], "strftime") \
                     else str(ev["date"])[:8].replace("-", "")
                if ds not in date_idx:
                    continue
                ilat = int(np.argmin(np.abs(GRID_LATS - ev["grid_lat"])))
                ilon = int(np.argmin(np.abs(GRID_LONS - ev["grid_lon"])))
                if not zone.cell_mask[ilat, ilon]:
                    continue
                t = date_idx[ds]
                event_api7.append(float(api7_stack[t, ilat, ilon]))
                event_rain1.append(float(rain1_stack[t, ilat, ilon]))

            if len(event_api7) >= 3:
                zone.T_api7  = float(np.percentile(event_api7,  percentile))
                zone.T_rain1 = float(np.percentile(event_rain1, percentile))
                zone.threshold_fitted = True
                log.debug(
                    f"  {zone_id}: {len(event_api7)} events, "
                    f"T_api7={zone.T_api7:.1f}mm, T_rain={zone.T_rain1:.1f}mm"
                )
            else:
                # Fallback: use zone-wide rainfall statistics (P75)
                zone_cells = np.where(zone.cell_mask)
                zone_api7  = api7_stack[:, zone_cells[0], zone_cells[1]].mean(axis=1)
                zone_rain1 = rain1_stack[:, zone_cells[0], zone_cells[1]].mean(axis=1)
                zone.T_api7  = float(np.percentile(zone_api7[zone_api7 > 0],  75)) \
                                if (zone_api7 > 0).any() else 40.0
                zone.T_rain1 = float(np.percentile(zone_rain1[zone_rain1 > 0], 75)) \
                                if (zone_rain1 > 0).any() else 15.0
                zone.threshold_fitted = False
                log.debug(
                    f"  {zone_id}: no events — using climatological fallback "
                    f"T_api7={zone.T_api7:.1f}mm, T_rain={zone.T_rain1:.1f}mm"
                )

        fitted = sum(1 for z in self.zones.values() if z.threshold_fitted)
        log.info(
            f"Zone thresholds computed: {fitted}/{len(self.zones)} fitted from events, "
            f"{len(self.zones)-fitted} using climatological fallback"
        )

    # ── Step 3 + 4: Anomaly Detection & Zone Flagging ────────────────────────

    def check_and_flag_zones(
        self,
        api7_stack: np.ndarray,
        rain1_stack: np.ndarray,
        target_t: int,
        anomaly_z_threshold: float = 2.0,
    ) -> dict[str, dict]:
        """
        For the target time step, compute zone-level rainfall metrics and
        flag zones where threshold is exceeded.

        A zone is FLAGGED when EITHER:
          (a) Zone mean API-7 > zone.T_api7  AND  zone mean R1 > zone.T_rain1
          (b) Zone rainfall anomaly z-score > anomaly_z_threshold

        Args:
            api7_stack:          [T, 80, 80] API-7 values.
            rain1_stack:         [T, 80, 80] daily R1 values.
            target_t:            Time index to evaluate.
            anomaly_z_threshold: Z-score cutoff for "anomalous" rainfall.

        Returns:
            dict: zone_id → {flagged, reason, api7_mean, rain1_mean, z_score}
        """
        T = api7_stack.shape[0]
        results = {}

        for zone_id, zone in self.zones.items():
            cells = np.where(zone.cell_mask)
            if len(cells[0]) == 0:
                continue

            # Current step metrics
            api7_now  = float(api7_stack[target_t,  cells[0], cells[1]].mean())
            rain1_now = float(rain1_stack[target_t, cells[0], cells[1]].mean())

            # Historical zone climatology (all time steps)
            rain1_hist = rain1_stack[:, cells[0], cells[1]].mean(axis=1)
            clim_mean  = float(rain1_hist.mean())
            clim_std   = float(rain1_hist.std()) + 1e-6   # avoid div-zero
            z_score    = (rain1_now - clim_mean) / clim_std

            # Flag logic
            ea_exceeded = (api7_now > zone.T_api7) and (rain1_now > zone.T_rain1)
            anomalous   = z_score > anomaly_z_threshold
            flagged     = ea_exceeded or anomalous

            reason = []
            if ea_exceeded:
                reason.append(
                    f"EA threshold exceeded (API7={api7_now:.1f}>{zone.T_api7:.1f}mm, "
                    f"Rain={rain1_now:.1f}>{zone.T_rain1:.1f}mm)"
                )
            if anomalous:
                reason.append(f"Anomalous rainfall (z={z_score:.2f}>{anomaly_z_threshold})")

            results[zone_id] = {
                "flagged":    flagged,
                "reason":     "; ".join(reason) if reason else "Normal",
                "api7_mean":  api7_now,
                "rain1_mean": rain1_now,
                "z_score":    z_score,
                "ea_exceeded": ea_exceeded,
                "anomalous":  anomalous,
            }

        n_flagged = sum(1 for r in results.values() if r["flagged"])
        log.info(
            f"Zone screening: {n_flagged}/{len(results)} zones flagged at t={target_t}"
        )
        return results

    # ── Step 5: Semi-zone Definition ─────────────────────────────────────────

    def get_semi_zones(self, zone_id: str) -> list[SemiZone]:
        """
        Subdivide a zone into 4×4 grid block semi-zones.

        Returns:
            List of SemiZone objects covering the zone.
        """
        zone = self.zones[zone_id]
        la0, la1 = zone.lat_indices
        lo0, lo1 = zone.lon_indices
        semi_zones = []
        sz_num = 1

        for la in range(la0, la1, SEMI_ZONE_BLOCK):
            for lo in range(lo0, lo1, SEMI_ZONE_BLOCK):
                la_end = min(la + SEMI_ZONE_BLOCK, la1)
                lo_end = min(lo + SEMI_ZONE_BLOCK, lo1)

                mask = np.zeros((GRID_N_LAT, GRID_N_LON), dtype=bool)
                mask[la:la_end, lo:lo_end] = True
                # Only keep cells that are actually in this zone
                mask &= zone.cell_mask

                if mask.sum() == 0:
                    continue

                semi_zones.append(SemiZone(
                    semi_zone_id  = f"{zone_id}_SZ{sz_num}",
                    zone_id       = zone_id,
                    lat_start_idx = la,
                    lon_start_idx = lo,
                    lat_end_idx   = la_end,
                    lon_end_idx   = lo_end,
                    cell_mask     = mask,
                ))
                sz_num += 1

        return semi_zones

    # ── Step 6: Semi-zone Susceptibility ─────────────────────────────────────

    def compute_semi_zone_susceptibility(
        self,
        semi_zone: SemiZone,
        terrain_feats: dict[str, np.ndarray],
        inventory: pd.DataFrame | None = None,
    ) -> dict:
        """
        Static susceptibility score for a semi-zone from terrain + history.

        Components:
          - slope_mean: mean slope (steeper → more susceptible)
          - twi_mean:   mean TWI (higher → more water accumulation)
          - prev_ls_density: count of historical landslide events per km²
          - susceptibility_score: weighted composite [0, 1]

        Returns:
            dict with susceptibility components and composite score.
        """
        cells = np.where(semi_zone.cell_mask)
        n_cells = len(cells[0])
        if n_cells == 0:
            return {"susceptibility_score": 0.0}

        slope      = terrain_feats.get("slope",    np.zeros((80, 80)))
        twi        = terrain_feats.get("twi",      np.zeros((80, 80)))
        curvature  = terrain_feats.get("curvature",np.zeros((80, 80)))

        slope_mean = float(np.nanmean(slope[cells[0], cells[1]]))
        twi_mean   = float(np.nanmean(twi[cells[0],   cells[1]]))
        curv_mean  = float(np.nanmean(np.abs(curvature[cells[0], cells[1]])))

        # Historical landslide density in this semi-zone
        prev_ls_count = 0
        if inventory is not None:
            for _, ev in inventory.iterrows():
                ilat = int(np.argmin(np.abs(GRID_LATS - ev["grid_lat"])))
                ilon = int(np.argmin(np.abs(GRID_LONS - ev["grid_lon"])))
                if semi_zone.cell_mask[ilat, ilon]:
                    prev_ls_count += 1
        area_km2       = n_cells * (11.1 ** 2)   # ~11.1 km per 0.1°
        prev_ls_density = prev_ls_count / max(area_km2, 1)

        # Normalise each component to [0,1] (rough domain knowledge bounds)
        norm_slope  = min(slope_mean / 45.0, 1.0)     # 45° = very steep
        norm_twi    = min(twi_mean / 15.0,  1.0)      # TWI 15 = very wet convergence
        norm_curv   = min(curv_mean * 1000, 1.0)      # curvature is tiny
        norm_ls     = min(prev_ls_density * 1000, 1.0)

        # Weighted susceptibility score
        score = (
            0.40 * norm_slope +
            0.25 * norm_twi   +
            0.15 * norm_curv  +
            0.20 * norm_ls
        )

        return {
            "slope_mean":        slope_mean,
            "twi_mean":          twi_mean,
            "curv_mean":         curv_mean,
            "prev_ls_count":     prev_ls_count,
            "prev_ls_density":   prev_ls_density,
            "susceptibility_score": float(np.clip(score, 0, 1)),
        }

    # ── Step 7: Trigger Algorithm ────────────────────────────────────────────

    def run_trigger(
        self,
        semi_zone: SemiZone,
        rain_feats: dict[str, np.ndarray],
        terrain_feats: dict[str, np.ndarray],
        target_t: int,
        model,                           # RF or TabNet
        feature_names: list[str],
        susceptibility: dict,
    ) -> dict:
        """
        Run the ML trigger model on all cells within a semi-zone for one date.

        Returns:
            dict with max_prob, mean_prob, n_warned_cells, alert_level
        """
        cells = np.where(semi_zone.cell_mask)
        if len(cells[0]) == 0:
            return {"max_prob": 0.0, "mean_prob": 0.0, "alert_level": "NONE"}

        rows = []
        for ilat, ilon in zip(cells[0], cells[1]):
            row = {}
            for name, arr in terrain_feats.items():
                row[name] = float(arr[ilat, ilon])
            for name, arr in rain_feats.items():
                row[name] = float(arr[target_t, ilat, ilon])
            rows.append(row)

        X = pd.DataFrame(rows)[feature_names].values.astype(np.float32)

        # Detect model type and predict
        try:
            from models.baseline_rf import predict_rf
            from sklearn.ensemble import RandomForestClassifier
            if isinstance(model, RandomForestClassifier):
                _, proba = predict_rf(model, X)
            else:
                from models.tabnet_model import predict_tabnet
                _, proba = predict_tabnet(model, X)
        except Exception as e:
            log.error(f"Trigger prediction failed: {e}")
            proba = np.zeros(len(rows))

        max_prob   = float(proba.max())
        mean_prob  = float(proba.mean())
        n_warned   = int((proba >= 0.5).sum())

        # Alert level — combines ML probability AND susceptibility
        susc_score = susceptibility.get("susceptibility_score", 0.0)
        combined   = 0.7 * max_prob + 0.3 * susc_score

        if combined >= 0.65:
            alert_level = "WARNING"
        elif combined >= 0.40:
            alert_level = "WATCH"
        else:
            alert_level = "NONE"

        return {
            "max_prob":       max_prob,
            "mean_prob":      mean_prob,
            "n_warned_cells": n_warned,
            "n_total_cells":  len(rows),
            "combined_score": combined,
            "alert_level":    alert_level,
        }

    # ── Step 8: Compile Full Warning Output ──────────────────────────────────

    def run_full_screening(
        self,
        api7_stack: np.ndarray,
        rain1_stack: np.ndarray,
        rain_feats: dict[str, np.ndarray],
        terrain_feats: dict[str, np.ndarray],
        target_t: int,
        model,
        feature_names: list[str],
        inventory: pd.DataFrame | None = None,
        anomaly_z_threshold: float = 2.0,
    ) -> list[ZoneAlert]:
        """
        Execute the full hierarchical screening pipeline for one time step.

        Flow:
          Zone screening → flag anomalous zones
              → Semi-zone susceptibility (flagged zones only)
                  → ML trigger → ZoneAlert per (zone, semi-zone)

        Returns:
            List of ZoneAlert objects (one per zone, including semi-zone alerts).
        """
        if not self.zones:
            raise RuntimeError("Call define_zones() before run_full_screening()")

        # Stage 1: Zone-level rainfall screening
        zone_results = self.check_and_flag_zones(
            api7_stack, rain1_stack, target_t, anomaly_z_threshold
        )

        alerts: list[ZoneAlert] = []

        for zone_id, zr in zone_results.items():
            zone_alert = ZoneAlert(
                zone_id          = zone_id,
                state            = self.zones[zone_id].state,
                alert_level      = "NONE",
                api7_zone_mean   = zr["api7_mean"],
                rain1_zone_mean  = zr["rain1_mean"],
                threshold_exceeded = zr["ea_exceeded"],
            )

            if not zr["flagged"]:
                # No escalation — skip semi-zone analysis
                alerts.append(zone_alert)
                continue

            # Stage 2: Semi-zone analysis (only for flagged zones)
            semi_zones = self.get_semi_zones(zone_id)
            zone_max_prob = 0.0
            sz_alerts = []

            for sz in semi_zones:
                # Susceptibility
                susc = self.compute_semi_zone_susceptibility(
                    sz, terrain_feats, inventory
                )
                # Trigger
                trigger = self.run_trigger(
                    sz, rain_feats, terrain_feats,
                    target_t, model, feature_names, susc
                )
                trigger["semi_zone_id"]    = sz.semi_zone_id
                trigger["susceptibility"]  = susc
                sz_alerts.append(trigger)
                zone_max_prob = max(zone_max_prob, trigger["max_prob"])

            # Escalate zone alert to highest semi-zone level
            all_levels  = [s["alert_level"] for s in sz_alerts]
            if "WARNING" in all_levels:
                zone_alert.alert_level = "WARNING"
            elif "WATCH" in all_levels:
                zone_alert.alert_level = "WATCH"
            else:
                zone_alert.alert_level = "NONE"

            zone_alert.max_prob         = zone_max_prob
            zone_alert.mean_prob        = float(np.mean([s["mean_prob"] for s in sz_alerts]))
            zone_alert.flagged_cells    = int(sum(s["n_warned_cells"] for s in sz_alerts))
            zone_alert.semi_zone_alerts = sz_alerts

            alerts.append(zone_alert)

        # Summary log
        warnings = [a for a in alerts if a.alert_level == "WARNING"]
        watches  = [a for a in alerts if a.alert_level == "WATCH"]
        log.info(
            f"Screening complete (t={target_t}): "
            f"{len(warnings)} WARNINGs, {len(watches)} WATCHes, "
            f"{len(alerts)-len(warnings)-len(watches)} clear zones"
        )
        return alerts

    # ── Utility ──────────────────────────────────────────────────────────────

    def alerts_to_dataframe(self, alerts: list[ZoneAlert]) -> pd.DataFrame:
        """Convert alert list to a flat DataFrame for dashboard/export."""
        rows = []
        for a in alerts:
            row = {
                "zone_id":        a.zone_id,
                "state":          a.state,
                "alert_level":    a.alert_level,
                "max_prob":       a.max_prob,
                "mean_prob":      a.mean_prob,
                "flagged_cells":  a.flagged_cells,
                "api7_mean":      a.api7_zone_mean,
                "rain1_mean":     a.rain1_zone_mean,
                "ea_exceeded":    a.threshold_exceeded,
                "n_semi_zones":   len(a.semi_zone_alerts),
            }
            rows.append(row)
        return pd.DataFrame(rows).sort_values(
            ["alert_level", "max_prob"],
            ascending=[True, False]
        ).reset_index(drop=True)

    def zone_summary(self) -> pd.DataFrame:
        """Summary table of all zones with their thresholds."""
        rows = []
        for zid, z in self.zones.items():
            n_cells = z.cell_mask.sum()
            rows.append({
                "zone_id": zid,
                "state":   z.state,
                "n_cells": n_cells,
                "lat_range": f"{GRID_LATS[z.lat_indices[0]]:.1f}–{GRID_LATS[min(z.lat_indices[1],79)]:.1f}°N",
                "lon_range": f"{GRID_LONS[z.lon_indices[0]]:.1f}–{GRID_LONS[min(z.lon_indices[1],79)]:.1f}°E",
                "T_api7_mm":  round(z.T_api7, 1),
                "T_rain_mm":  round(z.T_rain1, 1),
                "threshold_fitted": z.threshold_fitted,
            })
        return pd.DataFrame(rows)
