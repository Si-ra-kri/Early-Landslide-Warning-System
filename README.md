# Arunachal Pradesh Early Landslide Warning System — Research Prototype

Live demo: https://early-landslide-warning-system.vercel.app

Which parts of Arunachal Pradesh should be watched when it rains heavily? This app maps 737 zones, ranks how susceptible each is to landslides based on terrain and environment, and compares daily rainfall with that zone's monsoon history. It's a research prototype, not an official warning service.

The first load may take up to a minute while the free server wakes up.

An end-to-end, free-tier deployable research prototype for **Arunachal Pradesh, India** that combines:

- **737 contiguous analysis zones** (derived from an 82,519-cell 1 km grid using terrain, rainfall, LULC, soil, and geology features)
- **Historical rainfall baselines** from NASA GPM IMERG-Daily (June–September 2018–2022)
- **Daily live rainfall ingestion** from Open-Meteo (free, no key, CC BY 4.0) with retries and last-good fallback
- **Spatial cross-validation susceptibility model** (`RandomForestClassifier`, 5-fold longitudinal corridor `GroupKFold`, rainfall excluded)

> **Important honesty notice:** This is a **research prototype**, **NOT an official warning service**. Rainfall severity bands measure where daily rainfall sits within each zone's 2018–2022 June–September IMERG distribution. Susceptibility scores are relative terrain rankings (influenced by road-corridor inventory bias), **not guaranteed landslide probabilities**.

---

## Architecture

```mermaid
flowchart LR
  subgraph Data["External & Cached Data"]
    IMERG["NASA IMERG-Daily\n(2018-2022 Jun-Sep baseline)"]
    OM["Open-Meteo API\n(Daily + 1d forecast, free)"]
    GSI["GSI / Atlas Inventory\n(1,045 unique AP records)"]
  end

  subgraph Jobs["GitHub Actions (Free)"]
    CRON["daily_ingest.yml\n(01:30 UTC / 07:00 IST)"]
    CI["ci.yml\n(ruff + pytest + tsc + Playwright)"]
  end

  subgraph Cloud["Public Deployment (Free Tiers)"]
    FE["React + TypeScript + Leaflet\n(Vercel Hobby CDN)"]
    API["FastAPI Service\n(Render Free Docker)"]
    DB["PostgreSQL + PostGIS\n(Neon Free, 1 GB, no expiry)"]
    ALERT["Webhook / ntfy.sh\n(Test & threshold alerts)"]
  end

  IMERG -->|"737 zone CDFs\n(seed once)"| DB
  GSI -->|"Spatial-CV RF\n(ml/susceptibility.py)"| DB
  OM -->|"batched 0.1° grid\n(retries + fallback)"| CRON
  CRON --> DB
  CRON --> ALERT
  FE <-->|"HTTPS JSON/GeoJSON\n(gzip ~309 KB, ETag)"| API
  API <-->|"SQLAlchemy + PostGIS\n(ST_Contains lookup)"| DB
```

---

## Measured Model & Data Quality Results

| Check | Result |
|---|---|
| Zones seeded | **737** (simplified GeoJSON: `1.21 MB → 309 KB` gzipped, `-74%`) |
| Legacy terrain index (slope + TRI, median-clipped) | **ROC-AUC `0.4427`**, PR-AUC `0.1735` (720 LOW / 12 MOD / 5 HIGH) |
| **Spatial-CV Random Forest** (`ml/susceptibility.py`, 26 static features, no rain) | **ROC-AUC `0.7258`** (5 corridors), PR-AUC `0.3870`, Brier `0.1378` (442 LOW / 184 MOD / 111 HIGH) |
| IMERG vs Open-Meteo bias (1,098 Jun–Sep 2022 zone-days, `ml/bias_check.py`) | Open-Meteo avg **`16.19`** vs IMERG **`11.09` mm/day** (`+5.10 mm/day`, **`1.46×`**, `r=0.363`) |
| GSI free-text date audit (`ml/dated_events_audit.py`) | **8** valid dates in Arunachal (15 slides), **50** in NE India (93 slides) — *too few for zone-specific empirical trigger thresholds* |

---

## Quick Start (Fresh Clone)

### Option A — One-command Docker Compose (PostgreSQL/PostGIS + API + Frontend)
```bash
docker compose up --build
```
- Frontend: `http://localhost:8080`
- FastAPI docs: `http://localhost:8000/docs`
- Health check: `http://localhost:8000/api/health`

### Option B — Native (No Docker Required, SQLite dev DB)
```bash
# 1. Backend
cd backend
pip install -r requirements-dev.txt
python -m app.seed
python -m app.ingest          # real Open-Meteo daily run (~5–8s for 737 zones)
uvicorn app.main:app --reload --port 8000

# 2. Frontend (separate terminal)
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev   # http://localhost:5173
```

### Run Tests & Science Scripts
```bash
cd backend && ruff check app tests --ignore E501,B008 && pytest -q
cd frontend && npm run build
# Optional (requires outputs/zoning/ and cache/imerg_daily_arunachal/)
python ml/dated_events_audit.py
python ml/bias_check.py
python ml/susceptibility.py
```

---

## Demo Steps (2 Minutes)
1. Open the app — point out the **Research Prototype** banner and (outside Jun–Sep) the **Off-Season** notice.
2. In **Live Daily** mode, inspect today's real Open-Meteo observation date and tap **Tawang** or **Itanagar** to demonstrate PostGIS/spatial point-in-zone lookup + mini CDF bar chart.
3. Toggle **Susceptibility Source** between **Legacy Index** (720/737 LOW) and **Spatial-CV RF** (442 LOW / 184 MOD / 111 HIGH) on the **Susceptibility** map layer.
4. Switch to **Scenario Sim → Extreme (P95)** to show clearly labeled simulated storm escalation.
5. Open **Model & Data Honesty** (spatial-CV ROC-AUC, IMERG vs Open-Meteo `1.46×` bias factor, GSI dated-events audit) and **Operations & Test Alert** (run ledger + one-click test alert).

---

## Free-Tier Deployment Checklist
1. **Neon (Postgres + PostGIS):** Create free project → copy `DATABASE_URL` (`postgresql://...?sslmode=require`).
2. **GitHub Secrets:** Add `DATABASE_URL` and optional `ALERT_WEBHOOK_URL` (e.g., `https://ntfy.sh/<topic>`), then trigger **Daily Rainfall Ingestion** manually once.
3. **Render (FastAPI):** Deploy Blueprint (`render.yaml`), set `DATABASE_URL` and `CORS_ORIGINS=<your-vercel-url>`.
4. **Vercel (Frontend):** Import repo with Root Directory `frontend/`, set `VITE_API_URL=<your-render-url>`.

---

## Known Limitations
- **Not an official warning system** — no field validation, siren integration, or district authority sign-off.
- **Seasonality:** Historical IMERG CDFs only cover **June–September (2018–2022)**; winter/pre-monsoon comparisons are flagged as off-season.
- **Source difference:** Live rainfall (Open-Meteo NWP/ERA5) averages **`1.46×`** NASA IMERG during monsoon; UI provides an explicit bias-adjustment toggle rather than hiding the gap.
- **Reporting bias:** Landslide inventory points cluster near roads and inhabited valleys, so ML susceptibility scores partially reflect reporting density.
- **Insufficient dated events:** Only 8 distinct valid calendar dates exist in Arunachal free text (2 overlapping our 2018–2022 IMERG archive), so empirical rainfall-trigger thresholds are **not** claimed.
- **Free-tier cold starts:** Render Free sleeps after 15 min idle (~30–60s wake-up); frontend displays a wake-up notice, retries automatically, and offers an explicit offline snapshot fallback.

See `docs/decisions.md` for architecture decisions and `docs/interview.md` for the 3-minute demo script and Q&A.
