"""Operational entry point for the existing zone-aware pipeline.

It runs the proven grid/semi-zone model and adds stable five-tier fields to
the generated CSV without changing the training pipeline.
"""
from __future__ import annotations

import sys
import json
from pathlib import Path

import pandas as pd

from config import OUTPUT_DIR
from models.zone_alerts import ZoneAlertSystem
from run_pipeline import main
from viz.zone_map import save_zone_artifacts


def enrich_latest_alerts() -> Path | None:
    files = sorted(OUTPUT_DIR.glob("zone_alerts_*.csv"))
    if not files:
        return None
    path = files[-1]
    alerts = pd.read_csv(path)
    # The hierarchical engine reports WARNING/WATCH. Map it into the five-level
    # operational taxonomy while retaining the original field for compatibility.
    alerts["rainfall_zscore"] = 0.0
    alerts["historical_risk"] = 0.0
    enriched = ZoneAlertSystem().enrich(alerts)
    enriched.to_csv(path, index=False)
    summary_path = OUTPUT_DIR / "zone_summary.csv"
    if summary_path.exists():
        save_zone_artifacts(enriched, pd.read_csv(summary_path))
    (OUTPUT_DIR / "api_endpoints.json").write_text(json.dumps({
        "openapi": "/docs", "health": "/health", "zone_alerts": "/api/zone-alerts",
        "metrics": "/metrics"
    }, indent=2), encoding="utf-8")
    return path


if __name__ == "__main__":
    main()
    result = enrich_latest_alerts()
    if result:
        print(f"Five-tier zone alerts written to {result}")
