# Arunachal Pradesh Early Landslide Warning System (Research Prototype)

**Live demo:** https://early-landslide-warning-system.vercel.app

Which parts of Arunachal Pradesh should be watched when it rains heavily? This app maps 737 zones, ranks how susceptible each is to landslides based on terrain and environment, and compares daily rainfall with that zone’s monsoon history.

> **This is a research prototype, NOT an official warning service.** Susceptibility scores are relative rankings, not landslide probabilities.

*The first load may take up to a minute while the free server wakes up.*

![Scenario simulation showing zone priority under very heavy rainfall](docs/screenshot.png)

*Simulated rainfall scenario, not a live alert.*

## Features
- Interactive map of **737 analysis zones**, built from an 82,519-cell 1 km grid
- **Daily rainfall ingestion** from Open-Meteo (CC BY 4.0), with retries and last-good fallback
- Rainfall severity bands based on **NASA GPM IMERG** history (June–September, 2018–2022)
- **Random Forest susceptibility ranking**, with rainfall excluded from the model
- **Scenario simulation** for hypothetical rainfall levels
- Location lookup, test alerts and an ingestion run log

## Results
ROC-AUC measures how well zones with reported landslides are ranked above the others. 0.5 is random.

| Model (spatial cross-validation) | ROC-AUC | PR-AUC | Brier |
|---|---|---|---|
| Legacy terrain index (slope + TRI) | 0.443 | 0.173 | n/a |
| **Random Forest (selected)** | **0.726** | **0.387** | **0.138** |
| Histogram gradient boosting | 0.693 | 0.321 | 0.155 |
| Logistic regression | 0.681 | 0.301 | 0.149 |

Validation uses 5-fold `GroupKFold` over longitudinal corridors, so each fold is tested on an area the model did not train on. The Random Forest uses 26 static features.

| Class split (of 737 zones) | Low | Moderate | High |
|---|---|---|---|
| Legacy index | 720 | 12 | 5 |
| Random Forest | 442 | 184 | 111 |

## Known limitations
- **Not operational:** no field validation, siren integration or district authority sign-off.
- **Seasonality:** rainfall baselines cover June–September only. Other months are flagged as off-season.
- **Rainfall source mismatch:** across 1,098 monsoon zone-days in 2022, Open-Meteo averaged 16.19 mm/day and IMERG 11.09 mm/day (1.46×, r = 0.363). The optional bias toggle adjusts for the average gap, but does not make daily values match.
- **Reporting bias:** landslide records cluster near roads and inhabited valleys, so scores partly reflect where landslides get reported.
- **No rainfall trigger thresholds:** the inventory text has only 8 valid dates for Arunachal (50 for Northeast India), too few to derive them.

## Architecture

```mermaid
flowchart LR
  IMERG["NASA IMERG baseline"] -->|seed once| DB[("PostgreSQL + PostGIS<br/>Neon")]
  GSI["GSI / Atlas inventory<br/>1,045 unique AP records"] -->|model training| DB
  OM["Open-Meteo"] --> CRON["GitHub Actions<br/>daily, 07:00 IST"]
  CRON --> DB
  CRON --> ALERT["Webhook / ntfy.sh"]
  DB <--> API["FastAPI<br/>Render"]
  API <--> FE["React + TypeScript + Leaflet<br/>Vercel"]
```

## Run locally

### Docker
```bash
docker compose up --build
```
Frontend: `http://localhost:8080` · API docs: `http://localhost:8000/docs` · Health: `http://localhost:8000/api/health`

### Without Docker (SQLite)
```bash
# Terminal 1: backend
cd backend
pip install -r requirements-dev.txt
python -m app.seed
python -m app.ingest
uvicorn app.main:app --reload --port 8000

# Terminal 2: frontend (http://localhost:5173)
cd frontend
npm install
VITE_API_URL=http://localhost:8000 npm run dev
```

### Tests
```bash
cd backend && ruff check app tests --ignore E501,B008 && pytest -q
cd frontend && npm run build
```

### Analysis scripts (optional)
Run from the repository root. These require `outputs/zoning/` and `cache/imerg_daily_arunachal/`.
```bash
python ml/susceptibility.py
python ml/bias_check.py
python ml/dated_events_audit.py
```

## Deployment (free tiers)
1. **Neon:** create a project and copy its `DATABASE_URL` (with `sslmode=require`).
2. **GitHub Secrets:** add `DATABASE_URL` and optionally `ALERT_WEBHOOK_URL`, then run **Daily Rainfall Ingestion** once.
3. **Render:** deploy `render.yaml` and set `DATABASE_URL` and `CORS_ORIGINS`.
4. **Vercel:** set the root directory to `frontend/` and set `VITE_API_URL` to your Render URL.

Design decisions are in [`docs/decisions.md`](docs/decisions.md).
