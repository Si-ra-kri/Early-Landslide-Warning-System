"""
End-to-end pipeline orchestrator.

Runs all stages in sequence:
  1. Download / load IMERG daily grids
  2. Download / load NASADEM terrain
  3. Load landslide inventory (GLC + NSEDR)
  4. Compute terrain features
  5. Compute rainfall features + bias correction
  6. Fit EA threshold from training events
  7. Build feature matrix
  8. Train RF baseline + TabNet
  9. Evaluate on validation/test sets
 10. Generate hazard maps for a target date
 11. Save all outputs

Usage:
    python run_pipeline.py [--skip-download] [--skip-training] [--target-date YYYYMMDD]
"""

from __future__ import annotations

import argparse
import logging
import sys
from datetime import datetime
from pathlib import Path

import numpy as np
import pandas as pd

# Load .env if present
try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    pass

# ── Fix Unicode on Windows console (cp1252 can't encode arrows/dashes) ────────
import sys as _sys
if hasattr(_sys.stdout, "reconfigure"):
    _sys.stdout.reconfigure(encoding="utf-8", errors="replace")
if hasattr(_sys.stderr, "reconfigure"):
    _sys.stderr.reconfigure(encoding="utf-8", errors="replace")

# ── Configure logging ─────────────────────────────────────────────────────────
_console_handler = logging.StreamHandler(_sys.stdout)
_console_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
)
_file_handler = logging.FileHandler("pipeline.log", mode="w", encoding="utf-8")
_file_handler.setFormatter(
    logging.Formatter("%(asctime)s [%(levelname)s] %(name)s: %(message)s")
)
logging.basicConfig(level=logging.INFO, handlers=[_console_handler, _file_handler])
log = logging.getLogger("pipeline")

# ── Project imports ───────────────────────────────────────────────────────────
sys.path.insert(0, str(Path(__file__).parent))

from config import (
    TRAIN_YEARS, VAL_YEAR, TEST_YEAR, MONSOON_MONTHS,
    EARTHDATA_TOKEN, OPENTOPOGRAPHY_API_KEY,
    OUTPUT_DIR, BHARAT_ATLAS_ENABLED, BHARAT_ATLAS_PATH,
)

# FEATURE_MATRIX_PATH lives in features.feature_builder (not config)
from features.feature_builder import FEATURE_MATRIX_PATH


def parse_args():
    p = argparse.ArgumentParser(description="NE India Landslide Prediction Pipeline")
    p.add_argument("--skip-download",  action="store_true",
                   help="Skip IMERG/DEM download (use cached data)")
    p.add_argument("--skip-training",  action="store_true",
                   help="Skip model training (load saved models)")
    p.add_argument("--target-date",    type=str, default=None,
                   help="Date for hazard map generation (YYYYMMDD). "
                        "Defaults to last available date in training data.")
    p.add_argument("--no-tabnet",      action="store_true",
                   help="Skip TabNet, run RF only (faster for testing)")
    return p.parse_args()


# ─── Stage 1 + 2: Data download ───────────────────────────────────────────────

def stage_data(skip: bool) -> tuple[dict, np.ndarray]:
    """Download or load IMERG + DEM."""
    from data.imerg_fetcher import fetch_date_range, load_cached_grids
    from data.dem_fetcher import download_region_dem, load_region_dem

    # Date range for all years
    all_years = TRAIN_YEARS + [VAL_YEAR, TEST_YEAR]
    start = datetime(min(all_years), 6, 1)
    end   = datetime(max(all_years), 9, 30)

    if skip:
        log.info("─── Skipping download: loading cached IMERG grids ───")
        grids = load_cached_grids(start, end)
    else:
        log.info("─── Stage 1: IMERG download ───")
        _check_token()
        grids = fetch_date_range(start, end, monsoon_only=True)

    log.info(f"  Loaded {len(grids)} daily IMERG grids")

    log.info("─── Stage 2: NASADEM terrain ───")
    if not skip:
        _check_ot_key()
        download_region_dem()
    elev = load_region_dem()
    log.info(f"  Elevation grid shape: {elev.shape}, "
             f"range: {np.nanmin(elev):.0f}–{np.nanmax(elev):.0f} m")

    return grids, elev


# ─── Stage 3: Inventory ───────────────────────────────────────────────────────

def stage_inventory() -> pd.DataFrame:
    """Load and merge landslide event inventory."""
    from data.inventory import load_inventory
    log.info("─── Stage 3: Landslide inventory ───")
    inv = load_inventory()
    log.info(f"  Total events: {len(inv)}, "
             f"sources: {inv['source'].value_counts().to_dict()}")
    return inv


# ─── Stage 4: Terrain features ───────────────────────────────────────────────

def stage_terrain(elev: np.ndarray) -> dict:
    """Derive terrain features from elevation grid."""
    from features.terrain_features import extract_terrain_features
    log.info("─── Stage 4: Terrain features ───")
    feats = extract_terrain_features(elev)
    return feats


# ─── Stage 5: Rainfall features + bias correction ────────────────────────────

def stage_rainfall(grids: dict) -> tuple[list, dict]:
    """Compute rainfall features with optional Atlas Bharat bias correction."""
    from features.rainfall_features import build_rainfall_features
    log.info("─── Stage 5: Rainfall features ───")

    # Atlas Bharat — if you have a CSV at data_files/atlas_bharat_stations.csv
    atlas_df = _load_atlas_bharat()

    dates, feats = build_rainfall_features(grids, atlas_df=atlas_df)
    log.info(f"  Dates: {dates[0]} → {dates[-1]}, features: {list(feats.keys())}")
    return dates, feats


def _load_atlas_bharat() -> pd.DataFrame | None:
    """Try to load Atlas Bharat station data if available."""
    atlas_path = BHARAT_ATLAS_PATH
    legacy_path = Path("data_files") / "atlas_bharat_stations.csv"
    if not atlas_path.exists() and legacy_path.exists():
        atlas_path = legacy_path
    if not BHARAT_ATLAS_ENABLED and not atlas_path.exists():
        log.info("Atlas Bharat integration disabled; using IMERG-only rainfall.")
        return None
    if not atlas_path.exists():
        log.warning(
            "Atlas Bharat station file not found at data_files/atlas_bharat_stations.csv. "
            "Proceeding with uncorrected IMERG (bias correction will be skipped)."
        )
        return None
    try:
        df = pd.read_csv(atlas_path)
        log.info(f"  Atlas Bharat: {len(df)} station records loaded")
        return df
    except Exception as e:
        log.error(f"Failed to load Atlas Bharat data: {e}")
        return None


# ─── Stage 6: EA threshold fitting ───────────────────────────────────────────

def stage_threshold(
    inventory: pd.DataFrame,
    dates: list[str],
    rain_feats: dict,
) -> tuple[float, float]:
    """Fit event-antecedent threshold from training events."""
    from features.rainfall_features import fit_ea_threshold
    from config import GRID_LATS, GRID_LONS

    log.info("─── Stage 6: EA threshold fitting ───")
    train_events = inventory[inventory["year"].isin(TRAIN_YEARS)]

    if len(train_events) < 10:
        log.warning("Too few training events to fit threshold — using defaults (50mm, 20mm)")
        return 50.0, 20.0

    api7  = rain_feats["api_7"]
    r1    = rain_feats["R1"]
    date_idx = {d: i for i, d in enumerate(dates)}

    event_api7_vals = []
    event_rain_vals = []

    for _, ev in train_events.iterrows():
        ds   = ev["date"].strftime("%Y%m%d")
        if ds not in date_idx:
            continue
        t    = date_idx[ds]
        ilat = int(np.argmin(np.abs(GRID_LATS - ev["grid_lat"])))
        ilon = int(np.argmin(np.abs(GRID_LONS - ev["grid_lon"])))
        event_api7_vals.append(float(api7[t, ilat, ilon]))
        event_rain_vals.append(float(r1[t, ilat, ilon]))

    if not event_api7_vals:
        return 50.0, 20.0

    T_api, T_rain = fit_ea_threshold(
        np.array(event_api7_vals),
        np.array(event_rain_vals),
    )
    return T_api, T_rain


# ─── Stage 7: Feature matrix ─────────────────────────────────────────────────

def stage_feature_matrix(
    inventory, dates, rain_feats, terrain_feats, T_api, T_rain
):
    """Assemble the full feature matrix."""
    from features.rainfall_features import compute_threshold_flag

    # Add threshold flag to rain_feats
    rain_feats["threshold_flag"] = compute_threshold_flag(
        rain_feats["api_7"], rain_feats["R1"], T_api, T_rain
    )

    from features.feature_builder import build_feature_matrix, temporal_split
    log.info("─── Stage 7: Feature matrix ───")

    if FEATURE_MATRIX_PATH.exists():
        log.info(f"  Loading cached feature matrix from {FEATURE_MATRIX_PATH}")
        df = pd.read_csv(FEATURE_MATRIX_PATH)
    else:
        df = build_feature_matrix(inventory, dates, rain_feats, terrain_feats)

    train_df, val_df, test_df = temporal_split(df)
    return df, train_df, val_df, test_df


# ─── Stage 8: Training ───────────────────────────────────────────────────────

def stage_training(train_df, val_df, skip, no_tabnet):
    """Train RF baseline and TabNet."""
    from features.feature_builder import get_feature_columns

    feature_cols = get_feature_columns(train_df)
    X_train = train_df[feature_cols].values.astype(np.float32)
    y_train = train_df["label"].values.astype(int)
    X_val   = val_df[feature_cols].values.astype(np.float32)
    y_val   = val_df["label"].values.astype(int)

    rf_model = tabnet_model = None

    log.info("─── Stage 8a: Random Forest ───")
    from models.baseline_rf import train_rf, load_rf
    if skip:
        try:
            rf_model = load_rf()
            log.info("  Loaded saved RF model")
        except FileNotFoundError:
            log.warning("  No saved RF — training now")
            skip = False

    if not skip:
        rf_model = train_rf(X_train, y_train, feature_cols)

    if not no_tabnet:
        log.info("─── Stage 8b: TabNet ───")
        from models.tabnet_model import train_tabnet, load_tabnet
        if skip:
            try:
                tabnet_model = load_tabnet()
                log.info("  Loaded saved TabNet model")
            except FileNotFoundError:
                skip = False

        if not skip:
            # All grid cells as unlabelled pre-training data
            X_all = pd.concat([train_df, val_df])[feature_cols].values.astype(np.float32)
            tabnet_model = train_tabnet(
                X_train, y_train, X_val, y_val,
                feature_names=feature_cols,
                pretrain=True,
                X_unlabelled=X_all,
            )

    return rf_model, tabnet_model, feature_cols


# ─── Stage 9: Evaluation ─────────────────────────────────────────────────────

def stage_evaluation(
    rf_model, tabnet_model, test_df, feature_cols, no_tabnet
):
    """Evaluate models on test set."""
    from models.baseline_rf import predict_rf
    from models.evaluate import (
        compute_metrics, save_metrics, plot_roc_curves,
        plot_feature_importances, plot_confusion_matrix
    )

    log.info("─── Stage 9: Evaluation ───")
    X_test = test_df[feature_cols].values.astype(np.float32)
    y_test = test_df["label"].values.astype(int)

    all_metrics = []
    roc_inputs  = []

    if rf_model is not None:
        y_pred_rf, y_proba_rf = predict_rf(rf_model, X_test)
        m_rf = compute_metrics(y_test, y_proba_rf, model_name="Random Forest")
        all_metrics.append(m_rf)
        roc_inputs.append(("Random Forest", y_test, y_proba_rf))
        plot_confusion_matrix(y_test, y_pred_rf, "Random Forest")

    if tabnet_model is not None and not no_tabnet:
        from models.tabnet_model import predict_tabnet
        y_pred_tn, y_proba_tn = predict_tabnet(tabnet_model, X_test)
        m_tn = compute_metrics(y_test, y_proba_tn, model_name="TabNet")
        all_metrics.append(m_tn)
        roc_inputs.append(("TabNet", y_test, y_proba_tn))
        plot_confusion_matrix(y_test, y_pred_tn, "TabNet")

    if roc_inputs:
        plot_roc_curves(roc_inputs)

    # Feature importance plots
    rf_fi = tn_fi = None
    rf_fi_path = OUTPUT_DIR / "rf_feature_importances.csv"
    tn_fi_path = OUTPUT_DIR / "tabnet_feature_importances.csv"
    if rf_fi_path.exists():
        rf_fi = pd.read_csv(rf_fi_path)
    if tn_fi_path.exists() and not no_tabnet:
        tn_fi = pd.read_csv(tn_fi_path)
    plot_feature_importances(rf_fi, tn_fi)

    save_metrics(all_metrics)
    return all_metrics


# ─── Stage 10: Hazard map ────────────────────────────────────────────────────

def stage_hazard_map(
    rf_model, tabnet_model, terrain_feats, rain_feats, dates,
    inventory, feature_cols, target_date, no_tabnet
):
    """Generate hazard map for a target date."""
    from viz.hazard_map import create_hazard_map, build_geojson, save_geojson
    from models.baseline_rf import generate_hazard_grid_rf

    if target_date is None:
        target_date = dates[-1]
        log.info(f"No target date specified. Using last available: {target_date}")

    log.info(f"─── Stage 10: Hazard map for {target_date} ───")

    # Use TabNet if available, else RF
    model = None
    if tabnet_model is not None and not no_tabnet:
        from models.tabnet_model import generate_hazard_grid_tabnet
        proba_grid = generate_hazard_grid_tabnet(
            tabnet_model, terrain_feats, rain_feats, target_date, dates, feature_cols
        )
        model = "TabNet"
    elif rf_model is not None:
        proba_grid = generate_hazard_grid_rf(
            rf_model, terrain_feats, rain_feats, target_date, dates, feature_cols
        )
        model = "Random Forest"
    else:
        log.error("No trained model available for hazard map.")
        return

    # Daily rainfall for tooltip
    t_idx = dates.index(target_date)
    rain_grid = rain_feats["R1"][t_idx]

    # Events near target date for overlay
    target_dt = datetime.strptime(target_date, "%Y%m%d")
    try:
        if (inventory is not None
                and len(inventory) > 0
                and "date" in inventory.columns
                and hasattr(inventory["date"], "dt")):
            nearby_events = inventory[inventory["date"].dt.year == target_dt.year]
        else:
            nearby_events = None
    except Exception:
        nearby_events = None

    m = create_hazard_map(
        proba_grid, target_date,
        rain_grid=rain_grid,
        inventory_df=nearby_events,
    )
    geojson = build_geojson(proba_grid, target_date, rain_grid)
    save_geojson(geojson)
    log.info(f"  Hazard map ({model}) → {OUTPUT_DIR}/hazard_map.html")
    return proba_grid


# ─── Stage Z: Zone Manager (PRIMARY WORKFLOW) ─────────────────────────────────

def stage_zone_setup(inventory, dates, rain_feats):
    """Define 5–6 zones per NE state and fit per-zone EA thresholds."""
    from zones.zone_manager import ZoneManager

    log.info("─── Stage Z1: Define Zones (5–6 per NE state) ───")
    zm = ZoneManager()
    zm.define_zones()
    summary = zm.zone_summary()
    log.info(f"\n{summary.to_string(index=False)}")
    summary.to_csv(OUTPUT_DIR / "zone_summary.csv", index=False)

    log.info("─── Stage Z2: Fit Per-Zone Rainfall Thresholds ───")
    train_inv = inventory[inventory["year"].isin(TRAIN_YEARS)]
    zm.compute_zone_thresholds(
        rain_feats["api_7"], rain_feats["R1"], dates, train_inv
    )
    log.info("  Per-zone thresholds fitted.")
    return zm


def stage_zone_screening(zm, rain_feats, terrain_feats, dates,
                          target_date, model, feature_cols, inventory):
    """
    PRIMARY WORKFLOW — hierarchical zone screening for target date.

      Zone rainfall check
        → Flag anomalous zones
          → Semi-zone susceptibility (slope, TWI, prev LS)
            → ML trigger (RF / TabNet)
              → WARNING / WATCH / NONE per semi-zone
    """
    if target_date not in dates:
        target_date = dates[-1]

    target_t = dates.index(target_date)

    log.info(f"─── Stage Z3: Hierarchical Zone Screening ({target_date}) ───")
    alerts = zm.run_full_screening(
        api7_stack    = rain_feats["api_7"],
        rain1_stack   = rain_feats["R1"],
        rain_feats    = rain_feats,
        terrain_feats = terrain_feats,
        target_t      = target_t,
        model         = model,
        feature_names = feature_cols,
        inventory     = inventory,
    )

    alert_df   = zm.alerts_to_dataframe(alerts)
    alert_path = OUTPUT_DIR / f"zone_alerts_{target_date}.csv"
    alert_df.to_csv(alert_path, index=False)

    warnings = alert_df[alert_df["alert_level"] == "WARNING"]
    watches  = alert_df[alert_df["alert_level"] == "WATCH"]
    log.info(
        f"\n{'='*55}\n"
        f"  ZONE ALERT SUMMARY — {target_date}\n"
        f"{'='*55}\n"
        f"  ⚠️  WARNINGS : {len(warnings)}\n"
        f"  👁️  WATCHES  : {len(watches)}\n"
        f"  ✅  Clear    : {len(alert_df)-len(warnings)-len(watches)}\n"
        f"{'='*55}"
    )
    if len(warnings):
        log.info("WARNING zones:\n" +
                 warnings[["zone_id","state","max_prob","api7_mean","rain1_mean"]].to_string(index=False))

    return alerts, alert_df


# ─── Credential checks ───────────────────────────────────────────────────────

def _check_token():
    if not EARTHDATA_TOKEN:
        raise EnvironmentError(
            "EARTHDATA_TOKEN not set.\n"
            "  Add to .env: EARTHDATA_TOKEN=your_token_here"
        )

def _check_ot_key():
    if not OPENTOPOGRAPHY_API_KEY:
        raise EnvironmentError(
            "OPENTOPOGRAPHY_API_KEY not set.\n"
            "  Add to .env: OPENTOPOGRAPHY_API_KEY=your_key_here"
        )


# ─── Main ─────────────────────────────────────────────────────────────────────

def main():
    args = parse_args()
    log.info("=" * 60)
    log.info(" NE India Landslide — Hierarchical Zone → Semi-Zone Pipeline")
    log.info("=" * 60)

    # ── Data Ingestion ────────────────────────────────────────────────────────
    grids, elev       = stage_data(args.skip_download)
    inventory         = stage_inventory()
    terrain_feats     = stage_terrain(elev)
    dates, rain_feats = stage_rainfall(grids)

    # ── Zone Setup (PRIMARY) ──────────────────────────────────────────────────
    zm = stage_zone_setup(inventory, dates, rain_feats)

    # ── Global threshold (used for feature matrix building) ───────────────────
    T_api, T_rain = stage_threshold(inventory, dates, rain_feats)

    # ── Feature Matrix & Model Training ───────────────────────────────────────
    df, train_df, val_df, test_df = stage_feature_matrix(
        inventory, dates, rain_feats, terrain_feats, T_api, T_rain
    )
    rf_model, tabnet_model, feature_cols = stage_training(
        train_df, val_df, args.skip_training, args.no_tabnet
    )

    # ── Evaluation ────────────────────────────────────────────────────────────
    stage_evaluation(rf_model, tabnet_model, test_df, feature_cols, args.no_tabnet)

    # ── Primary model selection ───────────────────────────────────────────────
    primary_model = (tabnet_model if tabnet_model is not None and not args.no_tabnet
                     else rf_model)
    target_date   = args.target_date or dates[-1]

    # ── PRIMARY WORKFLOW: Hierarchical Zone Screening ─────────────────────────
    alerts, alert_df = stage_zone_screening(
        zm, rain_feats, terrain_feats, dates,
        target_date, primary_model, feature_cols, inventory
    )

    # ── Full-grid hazard map (visualization layer) ────────────────────────────
    stage_hazard_map(
        rf_model, tabnet_model, terrain_feats, rain_feats, dates,
        inventory, feature_cols, target_date, args.no_tabnet
    )

    log.info("=" * 60)
    log.info(" Pipeline complete.")
    log.info(f" Zone alerts  → outputs/zone_alerts_{target_date}.csv")
    log.info(f" Zone summary → outputs/zone_summary.csv")
    log.info(" Hazard map   → outputs/hazard_map.html")
    log.info(" Dashboard    → streamlit run app.py")
    log.info("=" * 60)


if __name__ == "__main__":
    main()
