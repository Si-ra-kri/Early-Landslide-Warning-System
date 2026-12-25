-- PostgreSQL + PostGIS schema for Arunachal Pradesh Early Landslide Warning Prototype
-- Safe to run multiple times (idempotent).

CREATE EXTENSION IF NOT EXISTS postgis;

CREATE TABLE IF NOT EXISTS zones (
    zone_id              TEXT PRIMARY KEY,
    area_km2             DOUBLE PRECISION NOT NULL,
    n_cells              INTEGER NOT NULL,
    centroid_lon         DOUBLE PRECISION NOT NULL,
    centroid_lat         DOUBLE PRECISION NOT NULL,
    dem_elev_m           DOUBLE PRECISION NOT NULL,
    dem_slope_deg        DOUBLE PRECISION NOT NULL,
    dem_tri              DOUBLE PRECISION NOT NULL,
    rain_mean            DOUBLE PRECISION NOT NULL,
    rain_cv              DOUBLE PRECISION NOT NULL,
    geology_class        TEXT NOT NULL,
    -- Baseline terrain index from original scenario_engine.py (legacy: 720/737 LOW)
    baseline_susc_score  DOUBLE PRECISION NOT NULL,
    baseline_susc_class  TEXT NOT NULL,
    -- Optional spatial-CV model score populated in Stage 5
    ml_susc_score        DOUBLE PRECISION,
    ml_susc_class        TEXT,
    ml_model_version     TEXT,
    -- IMERG 2018-2022 Jun-Sep monsoon rainfall quantiles (mm)
    r24_p50              DOUBLE PRECISION NOT NULL,
    r24_p75              DOUBLE PRECISION NOT NULL,
    r24_p90              DOUBLE PRECISION NOT NULL,
    r24_p95              DOUBLE PRECISION NOT NULL,
    r24_p99              DOUBLE PRECISION NOT NULL,
    r72_p50              DOUBLE PRECISION NOT NULL,
    r72_p75              DOUBLE PRECISION NOT NULL,
    r72_p90              DOUBLE PRECISION NOT NULL,
    r72_p95              DOUBLE PRECISION NOT NULL,
    r24_cdf              JSONB NOT NULL,
    r72_cdf              JSONB NOT NULL,
    cdf_pts              JSONB NOT NULL,
    -- Simplified GeoJSON geometry (fast mobile rendering)
    geometry_simple_json JSONB NOT NULL,
    -- Exact EPSG:4326 MultiPolygon for spatial queries (ST_Contains)
    geom                 geometry(MultiPolygon, 4326),
    updated_at           TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE INDEX IF NOT EXISTS idx_zones_geom ON zones USING GIST (geom);

CREATE TABLE IF NOT EXISTS ingestion_runs (
    id                 BIGSERIAL PRIMARY KEY,
    started_at         TIMESTAMPTZ NOT NULL,
    finished_at        TIMESTAMPTZ,
    status             TEXT NOT NULL CHECK (status IN ('running', 'success', 'partial', 'failed')),
    source             TEXT NOT NULL,
    is_simulated       BOOLEAN NOT NULL DEFAULT FALSE,
    observation_date   TEXT,
    zones_expected     INTEGER NOT NULL DEFAULT 0,
    zones_updated      INTEGER NOT NULL DEFAULT 0,
    fallback_used      BOOLEAN NOT NULL DEFAULT FALSE,
    error_message      TEXT,
    duration_ms        INTEGER,
    metadata_json      JSONB
);

CREATE INDEX IF NOT EXISTS idx_ingestion_runs_started ON ingestion_runs (started_at DESC);

CREATE TABLE IF NOT EXISTS zone_latest_status (
    zone_id            TEXT PRIMARY KEY REFERENCES zones(zone_id) ON DELETE CASCADE,
    run_id             BIGINT NOT NULL REFERENCES ingestion_runs(id) ON DELETE CASCADE,
    observation_date   TEXT NOT NULL,
    source             TEXT NOT NULL,
    is_simulated       BOOLEAN NOT NULL DEFAULT FALSE,
    r24_mm             DOUBLE PRECISION NOT NULL,
    r72_mm             DOUBLE PRECISION NOT NULL,
    r24_forecast_mm    DOUBLE PRECISION,
    pctl_r24           DOUBLE PRECISION NOT NULL,
    pctl_r72           DOUBLE PRECISION NOT NULL,
    pctl_effective     DOUBLE PRECISION NOT NULL,
    rainfall_severity  TEXT NOT NULL,
    susc_source        TEXT NOT NULL,
    susc_class         TEXT NOT NULL,
    priority           TEXT NOT NULL,
    season_status      TEXT NOT NULL,
    updated_at         TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS rainfall_history (
    id                 BIGSERIAL PRIMARY KEY,
    run_id             BIGINT NOT NULL REFERENCES ingestion_runs(id) ON DELETE CASCADE,
    zone_id            TEXT NOT NULL REFERENCES zones(zone_id) ON DELETE CASCADE,
    observation_date   TEXT NOT NULL,
    source             TEXT NOT NULL,
    r24_mm             DOUBLE PRECISION NOT NULL,
    r72_mm             DOUBLE PRECISION NOT NULL,
    r24_forecast_mm    DOUBLE PRECISION,
    priority           TEXT NOT NULL,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    UNIQUE (zone_id, observation_date, source)
);

CREATE INDEX IF NOT EXISTS idx_rainfall_history_zone_date
    ON rainfall_history (zone_id, observation_date DESC);

CREATE TABLE IF NOT EXISTS alert_events (
    id                 BIGSERIAL PRIMARY KEY,
    created_at         TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    kind               TEXT NOT NULL,
    channel            TEXT NOT NULL,
    status             TEXT NOT NULL,
    title              TEXT NOT NULL,
    message            TEXT NOT NULL,
    affected_zones     INTEGER NOT NULL DEFAULT 0,
    is_test            BOOLEAN NOT NULL DEFAULT FALSE,
    response_code      INTEGER,
    error_message      TEXT
);
