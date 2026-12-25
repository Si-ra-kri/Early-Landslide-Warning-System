# Project Progress — Arunachal Pradesh Early Landslide Warning Prototype

> Read this file first on any session restart. Updated after every working step.

## Status Summary
- **Current stage:** All local engineering, science, CI/CD, and docs complete — ready for final GitHub push & cloud deployment
- **Repo:** `C:\Users\siva\Documents\SIH Prototype 2026` (`main` branch, origin `Si-ra-kri/Early-Landslide-Warning-System`)
- **Public URL:** Pending user account connection (Neon + Render + Vercel)

## Done
- [x] **Stage 1: Audit & feasibility check** (`docs/audit.md`, `docs/decisions.md`)
- [x] **Stage 2: Backend API + DB + Docker** (`backend/`)
  - FastAPI (`app/main.py`) with GZip, CORS, request-ID logging, `/api/health`, `/api/zones` (ETag + simplified 309 KB gzip), `/api/zones/lookup` (PostGIS `ST_Contains` + Shapely fallback), `/api/zones/{id}`, `/api/meta`, `/api/status/latest`, `/api/runs`, `/api/scenario`, `/api/alerts/test`, `/api/alerts/recent`, `/api/ingest/run`.
  - Explicit PostGIS schema (`backend/sql/001_init.sql`) + SQLite compatibility for Docker-free dev & fast tests.
  - Idempotent `python -m app.seed` loads 737 zones + ML scores (`ml/artifacts/susceptibility_scores.json`).
  - `backend/Dockerfile`, `frontend/Dockerfile`, `docker-compose.yml`, `render.yaml`, `frontend/vercel.json`.
- [x] **Stage 3: Daily rainfall ingestion & scoring** (`backend/app/ingestion.py`, `app/ingest.py`, `app/scoring.py`)
  - Live Open-Meteo run verified: **737/737 zones updated in ~5–8s** (`2026-12-24`, `NORMAL: 626 / WATCH: 111 / WARNING: 0 / HIGH: 0` with ML susceptibility).
  - Exponential-backoff retries, `>=95%` coverage guard, last-good fallback ledger, `off_season` notice, `is_simulated` labeling.
- [x] **Stage 4: Tests, CI/CD, health, logging, test alert**
  - `backend/tests/` (`pytest`: 9 passed, `ruff`: clean).
  - `.github/workflows/ci.yml` & `.github/workflows/daily_ingest.yml`.
  - `frontend/playwright.config.ts` & `frontend/e2e/smoke.spec.ts`.
  - Webhook / `ntfy.sh` single test alert dispatcher with DB audit log fallback.
- [x] **Stage 5: Science upgrades (`ml/`)**
  - `ml/dated_events_audit.py`: **8 valid distinct dates in Arunachal (15 slides)**, 50 in NE India (93 slides) → honest verdict: insufficient for zone-specific empirical thresholds.
  - `ml/bias_check.py`: Open-Meteo (ERA5) vs NASA IMERG over 1,098 Jun–Sep 2022 zone-days → Open-Meteo `16.19` vs IMERG `11.09 mm/day` (`+5.10`, **`1.46×`**, `r=0.363`).
  - `ml/susceptibility.py`: 5-fold longitudinal corridor `GroupKFold` Random Forest (26 static features, rainfall excluded) → **ROC-AUC `0.7258`** vs legacy `0.4427`, PR-AUC `0.3870`, Brier `0.1378`, balanced bands (442 LOW / 184 MOD / 111 HIGH).
- [x] **Stage 6: TypeScript mobile frontend & documentation**
  - Upgraded `frontend/` to strict TypeScript + React 19 + Vite 8 + Leaflet (`tsc --noEmit && vite build`).
  - Rewrote `README.md` with Mermaid architecture diagram, setup, limitations, demo steps.
  - Wrote `docs/interview.md` (3-minute demo script, decision table, 10 likely Q&A).

## Needs From User To Go Live (Free Tiers)
1. Push local commits on `main` to `origin` (`git push origin main`).
2. Create free **Neon** Postgres project → copy `DATABASE_URL` (`postgresql://...?sslmode=require`).
3. Add `DATABASE_URL` (and optional `ALERT_WEBHOOK_URL=https://ntfy.sh/<topic>`) to **GitHub Actions Secrets** → run **Daily Rainfall Ingestion** once manually.
4. Create **Render** Free Blueprint from repo (`render.yaml`) → set `DATABASE_URL` & `CORS_ORIGINS`.
5. Import **Vercel** Hobby project (root `frontend/`) → set `VITE_API_URL=<render-url>`.
6. (Optional locally) Start Docker Desktop if you want to verify `docker compose up --build`.
