"""Phase 2: evidence-limited historical rainfall-trigger readiness analysis.

This intentionally does not infer dates, rainfall windows, control samples, or
thresholds when the supplied inventory cannot support them.  It produces the
Phase 2 tables and report required to demonstrate the complete research
workflow and to make the remaining data requirement explicit.
"""
from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import pandas as pd

from config import OUTPUT_DIR


ROOT = Path(__file__).parent
OUT = OUTPUT_DIR / "phase2"
ATLAS = ROOT / "data_files" / "atlas_arunachal.csv"
ZONES = OUTPUT_DIR / "zoning" / "final_zones.geojson"


def _temporal_classification(df: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Classify only timestamp/date/window information actually present."""
    # The supplied atlas has year-like INITIATION/REACTIVATION fields, but no
    # month/day/time.  A year is class D: it is unsuitable for event rainfall.
    year_only = df.get("INITIATION", pd.Series(index=df.index)).notna()
    year_only |= df.get("REACTIVATION", pd.Series(index=df.index)).notna()
    grade = pd.Series("D", index=df.index, dtype="object")
    reason = pd.Series("No exact date, timestamp, or bounded event window", index=df.index)
    reason.loc[year_only] = "Year-only initiation/reactivation value; no month/day"
    return grade, reason


def _activity_class(value: object) -> str:
    text = str(value).strip().casefold()
    if "reactivat" in text:
        return "reactivated"
    if "active" in text:
        return "new_or_active_unspecified"
    if "stabili" in text or "dormant" in text:
        return "stabilized_or_dormant"
    return "uncertain_or_other"


def main() -> None:
    if not ATLAS.exists() or not ZONES.exists():
        raise FileNotFoundError("Run Phase 1C and provide data_files/atlas_arunachal.csv first.")
    OUT.mkdir(parents=True, exist_ok=True)
    raw = pd.read_csv(ATLAS)
    required = {"LONGITUDE", "LATITUDE", "STATE"}
    missing = required - set(raw.columns)
    if missing:
        raise ValueError(f"Inventory is missing required spatial columns: {sorted(missing)}")

    df = raw[raw["STATE"].astype(str).str.contains("Arunachal", case=False, na=False)].copy()
    df["longitude"] = pd.to_numeric(df["LONGITUDE"], errors="coerce")
    df["latitude"] = pd.to_numeric(df["LATITUDE"], errors="coerce")
    valid = df["longitude"].between(90, 98) & df["latitude"].between(25, 31)
    df["valid_coordinates"] = valid
    df["temporal_usability"], df["temporal_reason"] = _temporal_classification(df)
    df["event_type"] = df.get("ACTIVITY", pd.Series(index=df.index)).map(_activity_class)
    df["inventory_source"] = "Arunachal Landslide Atlas / GSI supplied file"
    df["event_id"] = df.get("SLIDE_NO", df.get("OBJECTID", pd.Series(index=df.index))).astype(str)
    df["duplicate_event_id"] = df["event_id"].duplicated(keep=False)

    points = gpd.GeoDataFrame(
        df[valid].copy(), geometry=gpd.points_from_xy(df.loc[valid, "longitude"], df.loc[valid, "latitude"]),
        crs="EPSG:4326",
    )
    zones = gpd.read_file(ZONES)[["zone_id", "geometry"]].to_crs("EPSG:4326")
    joined = gpd.sjoin(points, zones, how="left", predicate="within").drop(columns="index_right")
    # Point duplication from a spatial join would be evidence of overlapping
    # final zones and is retained in the audit rather than silently discarded.
    assignments = joined.groupby("event_id")["zone_id"].nunique(dropna=True)
    joined["assignment_count"] = joined["event_id"].map(assignments).fillna(0).astype(int)
    joined["assignment_status"] = joined["assignment_count"].map(
        lambda n: "assigned_once" if n == 1 else ("outside_final_zone" if n == 0 else "multiple_zones")
    )

    event_cols = [
        "event_id", "OBJECTID", "longitude", "latitude", "STATE", "DISTRICT", "SLIDE_NAME",
        "ACTIVITY", "TRIGGERING", "INITIATION", "REACTIVATION", "event_type",
        "temporal_usability", "temporal_reason", "valid_coordinates", "duplicate_event_id",
        "zone_id", "assignment_count", "assignment_status", "inventory_source",
    ]
    event_cols = [c for c in event_cols if c in joined.columns]
    events = joined[event_cols].sort_values("event_id")
    events.to_csv(OUT / "landslide_event_table.csv", index=False)

    zone_counts = zones.drop(columns="geometry").copy()
    assigned = joined[joined["assignment_status"] == "assigned_once"].copy()
    counts = assigned.groupby("zone_id").agg(
        spatial_inventory_events=("event_id", "size"),
        temporally_usable_events=("temporal_usability", lambda x: int(x.isin(["A", "B", "C"]).sum())),
    )
    zone_counts = zone_counts.merge(counts, on="zone_id", how="left").fillna(0)
    zone_counts[["spatial_inventory_events", "temporally_usable_events"]] = zone_counts[[
        "spatial_inventory_events", "temporally_usable_events"
    ]].astype(int)
    zone_counts["threshold_data_status"] = "NO_EVENTS"
    zone_counts.loc[zone_counts["spatial_inventory_events"] > 0, "threshold_data_status"] = "INSUFFICIENT"
    zone_counts["status_reason"] = "No A/B/C temporally usable event records in supplied inventory"
    zone_counts.to_csv(OUT / "zone_event_counts.csv", index=False)

    # No dated events means rainfall values, controls, and thresholds must stay
    # empty—not be estimated from climatology or post-event rainfall.
    rainfall_cols = ["event_id", "zone_id", "temporal_usability", "R6", "R24", "R72", "R7", "R14", "R30", "status"]
    pd.DataFrame(columns=rainfall_cols).to_csv(OUT / "zone_rainfall_events.csv", index=False)
    pd.DataFrame(columns=["zone_id", "sample_date", "status", "reason"]).to_csv(
        OUT / "rainfall_control_samples.csv", index=False
    )
    thresholds = zone_counts[["zone_id", "spatial_inventory_events", "temporally_usable_events", "threshold_data_status"]].copy()
    thresholds["threshold_type"] = "NOT_ESTIMATED"
    thresholds["threshold_value"] = pd.NA
    thresholds["reason"] = "No event dates/times; rainfall trigger fitting would be unsupported"
    thresholds.to_csv(OUT / "zone_thresholds.csv", index=False)
    validation = thresholds[["zone_id", "threshold_data_status"]].copy()
    validation["validation_status"] = "NOT_RUN"
    validation["reason"] = "No temporally usable event/control sample pairs"
    validation.to_csv(OUT / "threshold_validation.csv", index=False)

    audit = {
        "input_file": str(ATLAS.relative_to(ROOT)),
        "records_in_state": int(len(df)),
        "columns": raw.columns.tolist(),
        "coordinate_columns": ["LONGITUDE", "LATITUDE"],
        "event_id_field": "SLIDE_NO",
        "activity_field": "ACTIVITY",
        "triggering_field": "TRIGGERING",
        "date_time_fields": [],
        "year_only_fields": ["INITIATION", "REACTIVATION"],
        "invalid_coordinates": int((~valid).sum()),
        "duplicate_event_ids": int(df["duplicate_event_id"].sum()),
        "temporal_usability": df["temporal_usability"].value_counts().to_dict(),
        "assigned_once": int((joined["assignment_status"] == "assigned_once").sum()),
        "outside_final_zone": int((joined["assignment_status"] == "outside_final_zone").sum()),
        "multiple_zone_assignments": int((joined["assignment_status"] == "multiple_zones").sum()),
    }
    (OUT / "inventory_audit.json").write_text(json.dumps(audit, indent=2), encoding="utf-8")

    report = f"""# Phase 2 report — historical rainfall-trigger analysis readiness

## Inventory audit

- Supplied Arunachal inventory records: **{audit['records_in_state']}**
- Valid coordinate records: **{int(valid.sum())}**
- Assigned to exactly one final Phase 1C zone: **{audit['assigned_once']}**
- Outside final state zoning: **{audit['outside_final_zone']}**
- Temporal usability: **{audit['temporal_usability'].get('A', 0)} A**, **{audit['temporal_usability'].get('B', 0)} B**, **{audit['temporal_usability'].get('C', 0)} C**, **{audit['temporal_usability'].get('D', 0)} D**.

## What is complete

- Final Phase 1C zones were used for point-in-polygon assignment.
- Inventory schema, coordinate validity, duplicate IDs, activity and triggering fields were audited.
- Zone-level spatial event counts and threshold-data sufficiency labels were produced.

## What cannot be estimated from the supplied data

The file has no exact timestamp, date, or bounded event-window field. Its
`INITIATION`/`REACTIVATION` values are only years when populated. Therefore no
event-level IMERG windows (R6/R24/R72/R7/R14/R30), control samples, empirical
thresholds, ROC-AUC, or rainfall-trigger map were calculated. Producing them
would require inventing dates or allowing post-event rainfall leakage.

IMERG remains a daily ~10 km source mapped onto the 1 km analysis cells; it is
not represented as independent 1 km rainfall observation.

## Required next input for empirical Phase 2 thresholds

Provide Bhu-Sanket records with an event date (minimum) or timestamp/window,
coordinates, and preferably a stable event ID/activity field. The same script
can then be extended to build only pre-event rainfall windows and matched
control/non-event samples.
"""
    (OUT / "PHASE2_REPORT.md").write_text(report, encoding="utf-8")
    prototype_summary = f"""# Arunachal Pradesh landslide research prototype

## Demonstrated workflow

1. A real Arunachal Pradesh boundary was divided into **82,519** valid 1 km
   cells in EPSG:32646.
2. Terrain, historical IMERG rainfall, ESA WorldCover LULC, SoilGrids and GLiM
   geology features were aggregated on that fixed grid.
3. Phase 1C consolidated the retained Phase 1B baseline of 1,885 contiguous
   zones into **737** contiguous final zones through adjacent similarity-based
   Ward merges (**1,148** similarity merges; **0** fallback merges).
4. Validation confirms 100% assignment and zero disconnected final zones.
5. The supplied Arunachal inventory was audited and spatially assigned to the
   final zones without altering zone boundaries.

## Phase 2 finding

The supplied inventory has **{audit['records_in_state']}** Arunachal records,
but no exact dates, timestamps, or bounded event windows. All records are
classified temporal-usability D. Empirical rainfall windows, controls and
zone-specific trigger thresholds are therefore **not estimated**. This is an
intentional scientific-safety outcome, not a pipeline failure.

## What this is / is not

This is a reproducible research prototype for environmental zoning and
rainfall-trigger readiness. It is not an operational landslide prediction or
warning system. Date-resolved Bhu-Sanket events are the required next input to
perform the event/control rainfall-trigger analysis.
"""
    (ROOT / "prototype_summary.md").write_text(prototype_summary, encoding="utf-8")
    print(f"Phase 2 evidence tables written to {OUT}")


if __name__ == "__main__":
    main()
