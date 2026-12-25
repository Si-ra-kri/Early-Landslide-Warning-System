# Architecture & Engineering Decisions

Format: **What**, **Why**, **Rejected**.

---

### ADR-001: Keep the 737 Phase 1C zones from `scenario_zones.geojson`
- **What:** Seed the database directly from `frontend/public/data/scenario_zones.geojson` instead of re-running Phase 1B/1C clustering.
- **Why:** The 737 zones already pass connectivity/assignment validation (0 missing props, 100% coverage). Re-running requires 6+ GB of cached rasters (`cache/`).
- **Rejected:** Rebuilding zones in Docker/CI — too slow, fragile, and adds zero user value for this deployment.

### ADR-002: Neon PostgreSQL + PostGIS instead of Render Postgres or SQLite
- **What:** Use Neon free tier with `postgis` extension for production DB; allow SQLite via SQLAlchemy in unit tests and Docker-free local dev (`DATABASE_URL=sqlite:///...`).
- **Why:** Neon free Postgres does not expire (unlike Render's 30-day free Postgres) and supports PostGIS natively (`ST_Contains`, `ST_SimplifyPreserveTopology`, GiST index). SQLite fallback keeps `pytest` fast (< 2s) and lets reviewers run locally even without Docker.
- **Rejected:** Render free Postgres (expires in 30 days); SQLite on Render (ephemeral filesystem wipes DB on spin-down/redeploy).

### ADR-003: Simplify GeoJSON geometries for map transfer, keep exact geometries in DB
- **What:** Store full EPSG:4326 MultiPolygons in PostGIS `zones.geom`. Serve simplified polygons on `GET /api/zones` (quantized / topology-preserving tolerance ~0.002°) with GZip and HTTP cache headers (`ETag` / `Cache-Control`).
- **Why:** Raw `scenario_zones.geojson` is 3.33 MB (1.21 MB gzip). Simplification + GZip dramatically improves mobile load time while keeping `GET /api/zones/lookup?lat=&lon=` spatially exact in PostGIS.
- **Rejected:** Serving raw 3.3 MB JSON directly on every load (slow on mobile over cellular) or dropping polygon detail in the DB.

### ADR-004: Open-Meteo for daily rainfall ingestion (not live NASA IMERG)
- **What:** Use Open-Meteo's free Forecast/Archive API (batched coordinate queries) for daily recent + 24h/72h rolling rainfall ingestion, scheduled via GitHub Actions.
- **Why:** Free, non-commercial, no API key required, 10,000 calls/day limit, reliable JSON API. NASA IMERG Final has ~3.5-month latency and requires Earthdata credentials/OPeNDAP. Because historical CDFs come from NASA IMERG (2018–2022 monsoon), we explicitly label the source difference in API responses and UI, and quantify the bias in `ml/bias_check.py`.
- **Rejected:** Live NASA IMERG OPeNDAP ingestion (high latency, flaky auth, slow in CI); AI/LLM APIs (forbidden by project limits).

### ADR-005: Separate static Vercel SPA + Render FastAPI service
- **What:** Deploy React/TypeScript/Vite frontend on Vercel Hobby and FastAPI API on Render Free Web Service.
- **Why:** Vercel serves static assets from a global CDN (instant initial paint on phones). Render supports Python/Docker containers cleanly. Frontend handles Render's ~1-min cold start gracefully with a visible wake-up banner, exponential retry, and an explicit optional offline snapshot view.
- **Rejected:** Running frontend + backend in a single Render container (slower first load, whole site sleeps when idle).

### ADR-006: GitHub Actions for daily cron ingestion (not in-process APScheduler)
- **What:** Run `python -m app.ingest` on a daily GitHub Actions schedule (01:30 UTC / 07:00 IST) writing directly to Neon Postgres, plus manual `workflow_dispatch`.
- **Why:** Render Free spins down after 15 minutes of inactivity, so an in-process scheduler (`APScheduler`) would never fire reliably. GitHub Actions provides execution history, logs, and retries for free.
- **Rejected:** In-process `APScheduler` on Render; paid Render Cron Jobs.

### ADR-007: Honest SQL-driven last-good fallback + ingestion run ledger
- **What:** Log every ingestion attempt in `ingestion_runs` (`running`, `success`, `partial`, `failed`). When Open-Meteo fails or returns incomplete data, keep the previous successful zone scores live and expose `last_good_run_at`, `stale`, and `season_status` (`monsoon` vs `off_season`) on every status response.
- **Why:** Demo-day reliability and honesty. Never silently serve zeros (the root bug in the original NE India prototype).
- **Rejected:** Overwriting scores with zeros on API failure; hiding staleness from users.

### ADR-008: Pinned dependency versions & explicit SQL schema (`001_init.sql`)
- **What:** Pin exact versions in `backend/requirements.txt` and `frontend/package.json`. Ship a concise `backend/sql/001_init.sql` alongside idempotent SQLAlchemy schema init.
- **Why:** Reproducible builds and easy interview walkthrough (any reviewer can read `001_init.sql` in 60 seconds).
- **Rejected:** `"latest"` tags in `package.json` (original repo used `"latest"` everywhere); heavy ORM migration scaffolding for a 5-table prototype.

### ADR-009: Generic webhook / ntfy.sh for the single test alert
- **What:** Implement one clean `ALERT_WEBHOOK_URL` dispatcher (JSON payload; works with free `ntfy.sh`, Discord, or Slack incoming webhooks). Also provide a dry-run mode that logs the alert to `alert_events` when no webhook is configured.
- **Why:** Zero cost, zero vendor lock-in, no SMTP credential hassle, and easily demonstrated live in an interview.
- **Rejected:** Paid SMS/email services (Twilio, SendGrid).

### ADR-010: Spatial cross-validation (`GroupKFold`) for susceptibility modeling
- **What:** In Stage 5, train a scikit-learn susceptibility model on real zone features (DEM, LULC, soil, geology — **excluding** rainfall so susceptibility stays static/terrain-based) against `atlas_arunachal.csv` landslide presence, evaluated with **spatial block `GroupKFold`** CV (never random K-fold) and honest class-balance reporting + calibration check (Brier score / reliability curve).
- **Why:** Random K-fold leaks spatially autocorrelated neighbors across train/test and exaggerates AUC. Excluding rainfall keeps static susceptibility cleanly separated from dynamic rainfall triggers.
- **Rejected:** Deep learning (TabNet/PyTorch — overkill for 737 zones and hard to calibrate/explain); claiming uncalibrated model scores are "landslide probabilities."
