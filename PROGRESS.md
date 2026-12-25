# Project Progress — Arunachal Pradesh Early Landslide Warning Prototype

> Read this file first on any session restart. Updated after every working step.

## Status Summary
- **Current stage:** Stage 2 — Thin API, DB, and React/TS frontend
- **Repo:** `C:\Users\siva\Documents\SIH Prototype 2026` (`main` branch, origin `Si-ra-kri/Early-Landslide-Warning-System`)
- **Public URL:** Not deployed yet (needs user accounts/secrets for Neon, Render, Vercel, and GitHub push)

## Done
- [x] **Stage 1: Audit & feasibility check** (`docs/audit.md`, `docs/decisions.md`)
  - Verified `scenario_zones.geojson`: 737 zones, 0 missing props, 3.33 MB raw / 1.21 MB gzip.
  - Verified `susc_class`: 720 LOW, 12 MODERATE, 5 HIGH (caused by median-centered clipping + 0.60 cutoff).
  - Verified `cache/imerg_daily_arunachal`: 732 real non-zero `.npy` grids (2018-06-01 to 2023-09-30; 2018–2022 used for CDFs, 2023 is 122-day holdout).
  - Verified `data_files/atlas_arunachal.csv`: 1,048 records, 3 duplicate `SLIDE_NO`, year-only `INITIATION`/`REACTIVATION` (mostly 0).
  - Verified `data_files/gsi_landslide_inventory.parquet`: 30,842 national rows, 8,546 NE rows, 1,048 Arunachal rows; free-text dates present (rough regex: 11 raw strings in AR, many false positives in NE).
  - Checked 2026 free tiers: Neon (1 GB, 100 CU-h, PostGIS free), Render (750 h/mo, 15m spin-down, ephemeral FS), Vercel Hobby (non-commercial, 100 GB/mo), Open-Meteo (free non-commercial, no key, 10k calls/day).
  - Verified no secrets are tracked in git (only `.env.example`).

## Next
- [ ] **Stage 2:** Build FastAPI + PostgreSQL/PostGIS backend (`backend/`) with idempotent seed from `scenario_zones.geojson`, simplified GeoJSON serving, and spatial point-in-zone lookup. Upgrade `frontend/` to clean TypeScript + mobile-responsive Leaflet UI. Add `Dockerfile` and `docker-compose.yml`.
- [ ] **Stage 3:** Add daily Open-Meteo rainfall ingestion (retries, backoff, timeouts, last-good fallback, data timestamps, out-of-season notice, bias documentation) + zone scoring persistence.
- [ ] **Stage 4:** Add pytest suite, Playwright smoke tests, GitHub Actions CI + daily ingest workflow, health/readiness endpoints, structured logging, and one clean test alert dispatch.
- [ ] **Stage 5:** Run reproducible GSI dated-events audit (`ml/dated_events_audit.py`), Open-Meteo vs IMERG bias check (`ml/bias_check.py`), and spatial-CV susceptibility model (`ml/susceptibility.py`) using real features + `atlas_arunachal.csv`.
- [ ] **Stage 6:** Update `README.md`, write `docs/interview.md`, verify local stack & tests, prepare deployment blueprint (`render.yaml`, `frontend/vercel.json`) and list exact user actions to go live.

## Blockers / Needs From User (when ready to deploy)
- Docker Desktop daemon is currently stopped locally (cannot run `docker compose` until started; Python/Node checks still run natively).
- Pushing to GitHub and creating/connecting free accounts on **Neon**, **Render**, and **Vercel** require user login & secrets (`DATABASE_URL`, `ADMIN_INGEST_KEY`, optional `ALERT_WEBHOOK_URL`).
