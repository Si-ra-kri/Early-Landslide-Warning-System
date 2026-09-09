"""
Central configuration for the NE India Landslide Prediction Prototype.
All modules import from here — never hardcode paths or credentials elsewhere.
"""
import os
from pathlib import Path

# ─── API CREDENTIALS (from environment variables — never hardcode) ────────────
EARTHDATA_TOKEN = os.environ.get("EARTHDATA_TOKEN")
OPENTOPOGRAPHY_API_KEY = os.environ.get("OPENTOPOGRAPHY_API_KEY")

# ─── STUDY REGION ─────────────────────────────────────────────────────────────
BBOX = {
    "west":  88.0,
    "east":  96.0,
    "south": 20.0,
    "north": 28.0,
}

# IMERG grid indices for the study region (VERIFIED against OPeNDAP)
# Lat: -89.95 + idx*0.1  →  idx=1100 → 20.05°N, idx=1179 → 27.95°N
# Lon: -179.95 + idx*0.1 →  idx=2680 → 88.05°E, idx=2759 → 95.95°E
IMERG_LAT_IDX = (1100, 1179)   # 80 cells, S→N
IMERG_LON_IDX = (2680, 2759)   # 80 cells, W→E
GRID_N_LAT    = 80
GRID_N_LON    = 80
GRID_RES_DEG  = 0.1

# Coordinate arrays for the output grid
import numpy as np
GRID_LATS = np.round(np.arange(20.05, 28.05, GRID_RES_DEG), 4)  # (80,)
GRID_LONS = np.round(np.arange(88.05, 96.05, GRID_RES_DEG), 4)  # (80,)

# ─── IMERG SETTINGS ───────────────────────────────────────────────────────────
# Using DAILY product (GPM_3IMERGDF) — 1 request/day instead of 48
# Saves ~5–8 hours of download time vs half-hourly (GPM_3IMERGHH)
IMERG_BASE_URL   = "https://gpm1.gesdisc.eosdis.nasa.gov/opendap/GPM_L3/GPM_3IMERGDF.07"
IMERG_PRODUCT    = "GPM_3IMERGDF"
IMERG_VERSION    = "07"
IMERG_VARIABLE   = "/Grid/precipitation"          # units: mm/day (pre-aggregated daily total)
IMERG_FILL_VALUE = -9999.9
IMERG_CACHE_HOURS = int(os.environ.get("IMERG_CACHE_HOURS", "24"))

# ─── OPENTOPOGRAPHY / NASADEM ─────────────────────────────────────────────────
OT_API_URL    = "https://portal.opentopography.org/API/globaldem"
OT_DEM_TYPE   = "NASADEM"
OT_OUTPUT_FMT = "GTiff"
OT_NODATA     = -32768

# ─── DATE RANGES ──────────────────────────────────────────────────────────────
# Monsoon months only (JJAS) to reduce download size
MONSOON_MONTHS  = [6, 7, 8, 9]
TRAIN_YEARS     = [2018, 2019, 2020, 2021]        # training set
VAL_YEAR        = 2022                             # validation / threshold fitting
TEST_YEAR       = 2023                             # held-out test set

# ─── FEATURE SETTINGS ─────────────────────────────────────────────────────────
# Rolling rainfall windows (days)
RAIN_WINDOWS  = [1, 3, 7, 14, 30]
API_K         = 0.88                              # API decay constant
SSP_SOIL_FC   = 100.0                             # mm — field capacity proxy (adjust per soil type)
MONSOON_START_DOY = 152                           # ~Jun 1
MONSOON_END_DOY   = 273                           # ~Sep 30

# ─── MODEL SETTINGS ───────────────────────────────────────────────────────────
RANDOM_STATE  = 42
NEGATIVE_RATIO = 3                                # non-events per event in training
TEST_FRAC     = 0.2

TABNET_PARAMS = {
    "n_d": 32,
    "n_a": 32,
    "n_steps": 4,
    "gamma": 1.3,
    "lambda_sparse": 1e-4,
    "optimizer_fn": "Adam",
    "optimizer_params": {"lr": 2e-3},
    "mask_type": "sparsemax",
    "max_epochs": 150,
    "patience": 20,
    "batch_size": 1024,
    "virtual_batch_size": 128,
}

RF_PARAMS = {
    "n_estimators": 300,
    "max_depth": None,
    "class_weight": "balanced",
    "n_jobs": -1,
    "random_state": RANDOM_STATE,
}

# ─── PATHS ────────────────────────────────────────────────────────────────────
ROOT_DIR        = Path(__file__).parent
CACHE_DIR       = ROOT_DIR / "cache"
CACHE_IMERG     = CACHE_DIR / "imerg_daily"
CACHE_DEM       = CACHE_DIR / "dem"
DATA_DIR        = ROOT_DIR / "data_files"
MODEL_SAVE_DIR  = ROOT_DIR / "saved_models"
OUTPUT_DIR      = ROOT_DIR / "outputs"

for d in [CACHE_DIR, CACHE_IMERG, CACHE_DEM, DATA_DIR, MODEL_SAVE_DIR, OUTPUT_DIR]:
    d.mkdir(parents=True, exist_ok=True)

# Optional operational data sources.  The pipeline remains usable with IMERG
# and NASADEM alone when these feeds have not been provisioned.
BHARAT_ATLAS_ENABLED = os.environ.get("BHARAT_ATLAS_ENABLED", "false").lower() == "true"
BHARAT_ATLAS_PATH = DATA_DIR / "bharat_atlas_realtime.csv"
MOSDAC_ENABLED = os.environ.get("MOSDAC_ENABLED", "false").lower() == "true"
MOSDAC_FTP_HOST = os.environ.get("MOSDAC_FTP_HOST", "ftps://mosdac.isro.gov.in")
MOSDAC_FTP_USER = os.environ.get("MOSDAC_FTP_USER")
MOSDAC_FTP_PASS = os.environ.get("MOSDAC_FTP_PASS")
BOUNDARIES_PATH = DATA_DIR / "nein_districts.geojson"
AUTO_FETCH_BOUNDARIES = os.environ.get("AUTO_FETCH_BOUNDARIES", "false").lower() == "true"

LOG_DIR = ROOT_DIR / "logs"
API_LOG_FILE = LOG_DIR / "api_access.log"
DATA_FETCH_LOG = LOG_DIR / "data_fetch.log"
ERROR_LOG_FILE = LOG_DIR / "errors.log"
LOG_DIR.mkdir(parents=True, exist_ok=True)

# ─── LANDSLIDE INVENTORY ──────────────────────────────────────────────────────
# NASA Global Landslide Catalog — public CSV (no auth required)
NASA_GLC_URL = (
    "https://data.nasa.gov/api/views/h9d8-neg4/rows.csv?accessType=DOWNLOAD"
)
GLC_CACHE_PATH  = DATA_DIR / "nasa_glc.csv"
NSEDR_PATH      = DATA_DIR / "nsedr_events.csv"   # place NSEDR CSV here if available

# ─── ALERT THRESHOLDS ─────────────────────────────────────────────────────────
HAZARD_LEVELS = {
    1: (0.00, 0.20),   # Very Low
    2: (0.20, 0.40),   # Low
    3: (0.40, 0.60),   # Moderate  ← alert trigger
    4: (0.60, 0.80),   # High
    5: (0.80, 1.00),   # Very High
}
ALERT_TRIGGER_LEVEL = 3

# ─── VALIDATION ───────────────────────────────────────────────────────────────
DETECTION_THRESHOLD = 0.5   # P > 0.5 → predicted positive

# ─── SPATIAL ZONING SYSTEM (Phase: 1km grid + contiguous zones) ──────────────
# Selected state is configurable — change STATE_OF_INTEREST to re-target any
# Northeastern state without code changes. The whole system derives its bbox
# and data extent from this single parameter where possible.

# Which NE state to zone.  Must match a state name in the boundary source.
STATE_OF_INTEREST = "Arunachal Pradesh"

# Analysis grid: true metric cells generated in a projected (metric) CRS,
# NOT by adding 0.01 degrees.  Cells are clipped to the real state polygon.
GRID_SIZE_METERS       = 1000        # 1 km x 1 km
CONNECTIVITY           = 8           # 4 or 8 — neighbour rule for zone adjacency
GRID_MIN_AREA_FRACTION = 0.30        # cell retained if polygon >= 30% of full cell

# Projected CRS in which the metric grid is built, aggregated and zoned.
# Arunachal Pradesh: UTM zone 46N (EPSG:32646) covers 90–96 °E (state centroid);
# documented in the zoning guide.  Swap to e.g. "EPSG:32645" for west-of-90 states.
STATE_PROJ_CRS = "EPSG:32646"

# Boundary handling — real boundary GeoJSON/Shapefile, never a rough bbox.
#   AUTO_FETCH: download authoritative boundary on first run if not local.
STATE_BOUNDARIES_DIR  = DATA_DIR / "state_boundaries"
AUTO_FETCH_BOUNDARY   = True

# Data coverage extension for the selected state.  The merged NE India cache
# stops at 96 °E / 28 °N; Arunachal extends beyond it.  When True, the pipeline
# uses the state-dedicated DEM/IMERG cache (see data/prep_state_data.py).
USE_STATE_DEDICATED_DATA = True

# ── Feature-group weights used for zone grouping ─────────────────────────────
# Scienctific rationale documented in ZONE_SYSTEM_GUIDE.md.  Groups whose source
# data is missing are dropped automatically and the remaining weights are
# renormalised so no weight is silently ignored.
RAIN_FEATURE_WEIGHT    = 0.30     # heavy-rainfall regime of the cell
TERRAIN_FEATURE_WEIGHT = 0.30     # elevation / slope / ruggedness / aspect
GEOLOGY_FEATURE_WEIGHT = 0.15     # lithology / faults
LULC_FEATURE_WEIGHT    = 0.15     # land-cover composition
SOIL_FEATURE_WEIGHT    = 0.10     # soil properties

# Optional static raster/vector sources consumed by feature_aggregation.
# Leave None to skip the group (weights renormalise automatically).
GEOLOGY_RASTER_PATH = None        # categorical GeoTIFF of lithology/geology class
LULC_RASTER_PATH    = None        # categorical GeoTIFF of land-cover class
SOIL_RASTER_PATH    = None        # categorical GeoTIFF of soil class
FAULT_VECTOR_PATH   = None        # line GeoJSON/Shapefile of major faults
RASTER_NODATA       = -9999.0

# ── Rainfall regime characterisation (cell-level signature over monsoon years) ─
# IMERG native resolution ~0.1 deg (~10 km) — cells are MAPPED onto the 1 km
# analysis grid; the source resolution is always preserved as a field.
RAIN_PERCENTILES          = [50, 75, 90, 95, 99]   # climatological percentiles (mm/day)
RAIN_THRESHOLDS_MM        = [50, 100, 150]         # "heavy rain" day thresholds — set
                                                   # from IMD heavy-rainfall definitions as
                                                   # the source data allows (>=64.5 mm 24h is
                                                   # the IMD "heavy rain" class).
RAIN_EVENT_MIN_MM         = 1.0                    # a "rain day" (mm/day)
RAIN_SOURCE_RESOLUTION_KM = 10                     # documented IMERG native scale

# ── Similarity / zone-merging controls ──────────────────────────────────────
SIMILARITY_THRESHOLD   = 2.2   # max merge distance in weighted, standardised
                               # feature space for similarity-driven merging
MIN_ZONE_AREA_KM2      = 20.0  # tiny zones are force-merged (most-similar neighbour)
MAX_ZONE_AREA_KM2      = 4000.0  # guard against runaway growth during tiny-zone cleanup
MIN_ZONE_CELLS_RATIO   = 1.0   # legacy cap (cells) — kept for compatibility
