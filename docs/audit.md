# Step 1 — Project Audit & Feasibility (< 1 page)

**Date:** 2026-12-25 · **Repo:** `Early-Landslide-Warning-System` (`main` @ `93be295`)

## What actually exists (verified)
| Item | Status | Notes |
|---|---|---|
| `frontend/public/data/scenario_zones.geojson` | Exists | **737** contiguous Arunachal Pradesh zones, EPSG:4326, **0** missing properties, 3.33 MB raw / 1.21 MB gzip. |
| `frontend/public/data/scenario_meta.json` | Exists | Bands, priority matrix, presets, credibility wording; baseline = 2018–2022 Jun–Sep (610 days). |
| `frontend/` (React + Vite + Leaflet) | Exists & builds | Currently JSX (`main.jsx`, `latest` unpinned deps), offline-only static bundle. `dist/` exists. |
| `outputs/zoning/final_grid_features.csv` | Exists (gitignored) | 82,519 1-km cells with DEM, IMERG, ESA WorldCover LULC, SoilGrids, GLiM geology, `zone_id`. |
| `cache/imerg_daily_arunachal/` | Exists (gitignored) | **732** real non-zero daily `.npy` grids (2018-06-01 to 2023-09-30; max 48–250 mm/day). **122** days in 2023 are unused holdout. |
| `data_files/atlas_arunachal.csv` | Exists | **1,048** Arunachal records, 3 duplicate `SLIDE_NO`, year-only `INITIATION` (993 zeros, 55 years). |
| `data_files/gsi_landslide_inventory.parquet` | Exists | **30,842** national, **8,546** NE, **1,048** Arunachal rows. Free-text columns contain dates (uncleaned regex hit 11 raw strings in AR, incl. typos like `16st July, 2016`; NE hits included dip/strike false positives like `0/10/270`). |
| Legacy README items (`api_server.py`, `models/`, `features/`) | Missing | `features/` and `models/` only have `__pycache__`. `api_server.py` does not exist. |
| Git secret hygiene | Clean | Only `.env.example` tracked; `.env` is gitignored. |
| Local tools | Ready | Python 3.10.10, Node 22.19.0, npm 10.9.3, Git, Docker CLI (daemon stopped). `gh` CLI not installed. |

## Key bugs & data gaps found
1. **Susceptibility index skew:** `susc_class` is **720 LOW / 12 MODERATE / 5 HIGH** because `scenario_engine.py` computes `clip((x - p50)/(p90 - p10), 0, 1)`, pushing half the zones to 0 and capping p90 near 0.50 — below the `0.60` LOW cutoff.
2. **Season mismatch:** Historical CDFs cover **June–September (2018–2022)** only. Today (December) is outside monsoon; UI must flag this clearly.
3. **Rainfall source mismatch:** Live daily rainfall cannot come from NASA IMERG Final in real time (months of latency, requires token). **Open-Meteo** (free, no key) is viable for daily recent + forecast rainfall, so we must document and measure the IMERG-vs-Open-Meteo bias.
4. **Dated events:** Very few verified Arunachal dates exist in GSI free text — **too few for reliable zone-specific empirical rainfall thresholds**, though we will verify rigorously in Stage 5.

## Free-tier feasibility (verified Dec 2026)
- **Neon PostgreSQL + PostGIS:** Free forever, 1 GB storage, 100 CU-h/mo, scale-to-zero after 5 min, PostGIS built-in.
- **Render Web Service:** Free, 750 instance h/mo, 512 MB RAM, ephemeral FS, spins down after 15 min idle (~1 min cold start). *Do not use Render Postgres free (expires in 30 days) — use Neon.*
- **Vercel Hobby:** Free, non-commercial personal use, 100 GB/mo bandwidth, 100 MB max file.
- **GitHub Actions:** Free for public repos (2,000 min/mo for private).
- **Open-Meteo API:** Free non-commercial (CC BY 4.0), no key, 10,000 calls/day (600/min, 5,000/hr).

## Verdict: **FEASIBLE — proceed with thin vertical slice first**
All core assets are real and reusable without rebuilding the 737 zones. We will keep existing scripts/data intact, build a clean `backend/` (FastAPI + PostGIS/SQLAlchemy), upgrade `frontend/` to TypeScript with mobile polish, wire daily Open-Meteo ingestion + CI + alert test, and add a real spatial-CV susceptibility model in Stage 5.
