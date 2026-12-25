"""Integration tests for FastAPI routes, ingestion fallback, and test alert."""

from __future__ import annotations

from app import db
from app.ingestion import run_ingestion


def test_health_and_zones_roundtrip(client):
    h = client.get("/api/health")
    assert h.status_code == 200
    body = h.json()
    assert body["status"] == "ok"
    assert body["zones_count"] == 737
    assert body["database"] == "ok"

    z = client.get("/api/zones")
    assert z.status_code == 200
    etag = z.headers.get("etag")
    assert etag
    gj = z.json()
    assert gj["type"] == "FeatureCollection"
    assert len(gj["features"]) == 737

    # Conditional GET returns 304
    cached = client.get("/api/zones", headers={"If-None-Match": etag})
    assert cached.status_code == 304

    # Lookup works for a known zone centroid
    p0 = gj["features"][0]["properties"]
    lk = client.get("/api/zones/lookup", params={"lat": p0["centroid_lat"], "lon": p0["centroid_lon"]})
    assert lk.status_code == 200
    assert lk.json()["zone_id"] == p0["zone_id"]

    # Detail route works
    detail = client.get(f"/api/zones/{p0['zone_id']}")
    assert detail.status_code == 200
    assert detail.json()["zone_id"] == p0["zone_id"]

    # Unknown zone returns 404
    assert client.get("/api/zones/NO_SUCH_ZONE").status_code == 404


def test_scenario_and_meta_honesty_notice(client):
    meta = client.get("/api/meta")
    assert meta.status_code == 200
    m = meta.json()
    assert "not an official" in m["disclaimer"].lower()
    assert "open-meteo" in m["source_mismatch_note"].lower()

    sc = client.get("/api/scenario", params={"preset": "EXTREME"})
    assert sc.status_code == 200
    s = sc.json()
    assert s["is_simulated"] is True
    assert s["priority_counts"]["HIGH"] == 737


def test_simulated_ingestion_and_last_good_fallback(client, monkeypatch):
    # First run succeeds with clearly labeled simulated data
    r1 = client.post("/api/ingest/run", params={"simulate": "HEAVY"})
    assert r1.status_code == 200
    d1 = r1.json()
    assert d1["status"] == "success"
    assert d1["is_simulated"] is True
    assert d1["zones_updated"] == 737

    # Simulate an upstream Open-Meteo failure and verify last-good status is retained
    def boom(_zones):
        raise RuntimeError("Open-Meteo HTTP 503 simulated outage")

    monkeypatch.setattr("app.ingestion.fetch_open_meteo_for_zones", boom)
    with db.SessionLocal() as session:
        failed_run = run_ingestion(session)
        assert failed_run.status == "failed"
        assert failed_run.fallback_used is True

    st = client.get("/api/status/latest")
    assert st.status_code == 200
    sb = st.json()
    assert sb["has_live_data"] is True
    assert sb["fallback_used"] is True
    assert sb["last_attempt_status"] == "failed"
    assert len(sb["zones"]) == 737

    runs = client.get("/api/runs")
    assert runs.status_code == 200
    assert len(runs.json()) == 2


def test_test_alert_logs_cleanly_without_webhook(client):
    resp = client.post(
        "/api/alerts/test",
        json={"title": "Smoke Test", "message": "Prototype test alert check"},
    )
    assert resp.status_code == 200
    data = resp.json()
    assert data["is_test"] is True
    assert data["status"] == "logged"
    assert data["channel"] == "db_log_only"

    recent = client.get("/api/alerts/recent")
    assert recent.status_code == 200
    assert any(e["title"] == "Smoke Test" for e in recent.json())
