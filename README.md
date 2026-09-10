# NE India Landslide Prediction Prototype

A data-driven landslide susceptibility, hazard nowcasting, and risk assessment system for Northeast India.

## Operational zone demo
The zone-aware entry point produces hierarchical grid/semi-zone alerts plus a
five-tier operational label suitable for a local dashboard or API:

```bash
python run_pipeline_zones.py
uvicorn api_server:app --host 127.0.0.1 --port 8000
```

See `ZONE_SYSTEM_GUIDE.md`, `API_SETUP_GUIDE.md`, and `API_DOCUMENTATION.md`.
For a cached stakeholder presentation, see `DEMO_INSTRUCTIONS.md`; for a
local-server setup, see `DEPLOYMENT_GUIDE.md`.

## Data Sources
| Source | Status | Usage |
|--------|--------|-------|
| NASA IMERG GPM (OPeNDAP) | ✅ VERIFIED | Gridded rainfall backbone |
| OpenTopography NASADEM | ✅ VERIFIED | Terrain features (slope, TWI, etc.) |
| Atlas Bharat AWS | ⚠️ Partial | Bias correction for IMERG |
| NASA Global Landslide Catalog | ✅ Public | Training labels |
| NSEDR | ⚠️ Place CSV in `data_files/` | Additional labels |

## Setup

### 1. Install dependencies
```bash
pip install -r requirements.txt
```

### 2. Set environment variables
```bash
# Windows PowerShell
$env:EARTHDATA_TOKEN = "your_token_here"
$env:OPENTOPOGRAPHY_API_KEY = "your_key_here"

# Or create a .env file (never commit this)
EARTHDATA_TOKEN=your_token_here
OPENTOPOGRAPHY_API_KEY=your_key_here
```

### 3. (Optional) Add NSEDR data
Place your NSEDR CSV at `data_files/nsedr_events.csv` with columns:
`latitude, longitude, date, district, state`

### 4. Run the pipeline
```bash
# Full pipeline (downloads data, trains model, generates outputs)
python run_pipeline.py

# Skip download if cache exists
python run_pipeline.py --skip-download

# Launch the NER-LAMP React frontend (scenario-based demonstration)
cd frontend
npm install
npm run dev          # http://localhost:5173
```

## Project Structure
```
├── config.py                  # All settings — edit this first
├── run_pipeline.py            # End-to-end orchestrator
├── run_phase1c.py             # Phase 1C zone consolidation driver
├── scenario_engine.py         # Phase 2C scenario warning engine (shared)
├── build_scenario_data.py     # Builds the React data bundle
├── frontend/                  # NER-LAMP React (Vite) frontend
│   ├── src/main.jsx           # Interactive scenario map + engine
│   └── public/data/           # scenario_zones.geojson + scenario_meta.json
├── data/
│   ├── imerg_fetcher.py       # IMERG OPeNDAP download & caching
│   ├── dem_fetcher.py         # OpenTopography NASADEM retrieval
│   └── inventory.py           # Landslide event labels (GLC + NSEDR)
├── features/
│   ├── terrain_features.py    # Slope, aspect, TWI, curvature
│   ├── rainfall_features.py   # Rolling windows, API, SSP, bias correction
│   └── feature_builder.py     # Assembles final feature matrix
├── models/
│   ├── baseline_rf.py         # Random Forest baseline
│   ├── tabnet_model.py        # TabNet (primary model)
│   └── evaluate.py            # POD, FAR, ROC-AUC, lead time
├── viz/
│   └── hazard_map.py          # Folium/Plotly hazard choropleth
├── cache/                     # Downloaded data cache (auto-created)
├── data_files/                # Static inputs (place NSEDR here)
├── saved_models/              # Trained model artifacts
└── outputs/                   # Generated maps and CSVs
```

## Pipeline Stages
```
IMERG OPeNDAP → daily_rainfall cache
NASADEM       → terrain_features
Atlas Bharat  → bias_correction (if available, else IMERG-only)
NASA GLC      → landslide labels
                    ↓
            feature_matrix.csv
                    ↓
     RF baseline  +  TabNet
                    ↓
     hazard_probability_map.geojson
                    ↓
     NER-LAMP React frontend (scenario demonstration)
```

## Outputs
- `outputs/hazard_map.html` — interactive Folium map
- `outputs/hazard_map.geojson` — GeoJSON for GIS integration
- `outputs/feature_matrix.csv` — full training dataset
- `outputs/validation_metrics.json` — POD, FAR, AUC
- `outputs/feature_importances.csv` — RF + TabNet feature rankings
