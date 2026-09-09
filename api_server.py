"""Local FastAPI service exposing the latest generated zone alert CSV."""
from __future__ import annotations

from datetime import datetime, timezone
from pathlib import Path

import pandas as pd
from fastapi import FastAPI, HTTPException
from prometheus_client import Counter, generate_latest
from starlette.responses import Response

from config import OUTPUT_DIR
from data.imerg_fetcher import cache_freshness

app = FastAPI(title="NE India Landslide Early Warning API", version="2.0")
REQUESTS = Counter("landslide_api_requests_total", "API requests", ["endpoint"])


def latest_alert_file() -> Path | None:
    files = sorted(OUTPUT_DIR.glob("zone_alerts_*.csv"), reverse=True)
    return files[0] if files else None


@app.get("/health")
def health():
    REQUESTS.labels("health").inc()
    current = latest_alert_file()
    return {"status": "ok", "latest_alert_file": current.name if current else None,
            "imerg_cache": cache_freshness(),
            "time": datetime.now(timezone.utc).isoformat()}


@app.get("/api/zone-alerts")
def zone_alerts(state: str | None = None):
    REQUESTS.labels("zone_alerts").inc()
    path = latest_alert_file()
    if path is None:
        raise HTTPException(404, "No alert output exists; run run_pipeline_zones.py first.")
    alerts = pd.read_csv(path)
    if state:
        alerts = alerts[alerts["state"].str.casefold() == state.casefold()]
    return {"generated_for": path.stem.removeprefix("zone_alerts_"), "count": len(alerts),
            "alerts": alerts.where(pd.notna(alerts), None).to_dict(orient="records")}


@app.get("/metrics", include_in_schema=False)
def metrics():
    return Response(generate_latest(), media_type="text/plain; version=0.0.4")
