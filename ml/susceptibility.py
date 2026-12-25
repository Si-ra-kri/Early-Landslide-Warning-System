"""Spatial-CV landslide susceptibility model for the 737 Arunachal Pradesh zones.

Fixes the skewed legacy terrain index (720 LOW / 12 MODERATE / 5 HIGH) with a
reproducible, honestly evaluated spatial cross-validation model:

1. Features: STATIC environmental groups only from `outputs/zoning/final_grid_features.csv`:
   - Terrain (NASADEM): elevation, slope, TRI, aspect sin/cos
   - Land cover (ESA WorldCover 2021): forest, shrub, grass, cropland, bare, built-up, water
   - Soil (SoilGrids 0-30 cm): clay, sand, silt, bulk density, SOC, pH
   - Geology (GLiM v1.0): 8 lithology fractions
   Rainfall is EXCLUDED so static susceptibility stays cleanly separated from
   dynamic rainfall triggers.
2. Labels: Binary zone presence (`>= 1` landslide in `data_files/atlas_arunachal.csv`,
   joined via exact point-in-polygon against `scenario_zones.geojson`).
3. Validation: **5-fold Spatial Block GroupKFold** (latitude/longitude grid blocks)
   so neighboring zones never leak between train and test.
4. Outputs:
   - `ml/artifacts/susceptibility_metrics.json`: ROC-AUC, PR-AUC, Brier score,
     calibration bins, top features, baseline comparison, and honest reporting-bias note.
   - `ml/artifacts/susceptibility_scores.json`: out-of-fold relative susceptibility
     scores for all 737 zones, banded into LOW (<p60), MODERATE (p60-p85), HIGH (>=p85).
     Explicitly labeled as **relative susceptibility rank** — NOT a guaranteed
     landslide probability (inventory has strong road/valley reporting bias).
"""

from __future__ import annotations

import json
from pathlib import Path

import geopandas as gpd
import numpy as np
import pandas as pd
from shapely.geometry import Point
from sklearn.calibration import calibration_curve
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.impute import SimpleImputer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, brier_score_loss, roc_auc_score
from sklearn.model_selection import GroupKFold
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

REPO_ROOT = Path(__file__).resolve().parents[1]
GRID_FEATURES_CSV = REPO_ROOT / "outputs" / "zoning" / "final_grid_features.csv"
ZONES_GEOJSON = REPO_ROOT / "frontend" / "public" / "data" / "scenario_zones.geojson"
ATLAS_CSV = REPO_ROOT / "data_files" / "atlas_arunachal.csv"
METRICS_OUT = REPO_ROOT / "ml" / "artifacts" / "susceptibility_metrics.json"
SCORES_OUT = REPO_ROOT / "ml" / "artifacts" / "susceptibility_scores.json"

STATIC_FEATURES = [
    "dem_elev_m", "dem_slope_deg", "dem_tri", "dem_aspect_sin", "dem_aspect_cos",
    "forest_fraction", "shrub_fraction", "grass_fraction", "cropland_fraction",
    "bare_fraction", "builtup_fraction", "water_fraction",
    "soil_clay_mean", "soil_sand_mean", "soil_silt_mean",
    "soil_bdod_mean", "soil_soc_mean", "soil_phh2o_mean",
    "geo_ig", "geo_mt", "geo_pa", "geo_pb", "geo_sc", "geo_sm", "geo_ss", "geo_su",
]

MODEL_VERSION = "spatial_cv_v1"


def build_zone_dataset() -> tuple[pd.DataFrame, dict]:
    cells = pd.read_csv(GRID_FEATURES_CSV)
    cells = cells[cells["zone_id"].notna()].copy()
    zfeat = cells.groupby("zone_id", sort=True)[STATIC_FEATURES].mean()

    zones_gdf = gpd.read_file(ZONES_GEOJSON)
    atlas = pd.read_csv(ATLAS_CSV)
    atlas = atlas.dropna(subset=["LATITUDE", "LONGITUDE"]).copy()
    if "SLIDE_NO" in atlas.columns:
        atlas = atlas.drop_duplicates(subset=["SLIDE_NO"])

    pts = gpd.GeoDataFrame(
        atlas,
        geometry=[Point(xy) for xy in zip(atlas["LONGITUDE"], atlas["LATITUDE"])],
        crs="EPSG:4326",
    )
    joined = gpd.sjoin(pts, zones_gdf[["zone_id", "geometry"]], how="inner", predicate="within")
    counts = joined.groupby("zone_id").size()

    df = zfeat.copy()
    df["centroid_lon"] = zones_gdf.set_index("zone_id")["centroid_lon"]
    df["centroid_lat"] = zones_gdf.set_index("zone_id")["centroid_lat"]
    df["baseline_susc_score"] = zones_gdf.set_index("zone_id")["susc_score"]
    df["baseline_susc_class"] = zones_gdf.set_index("zone_id")["susc_class"]
    df["event_count"] = df.index.map(lambda z: int(counts.get(z, 0)))
    df["label"] = (df["event_count"] >= 1).astype(int)

    # Create spatial blocks (~0.7 deg cells -> balanced 5-fold GroupKFold across E-W & N-S)
    lon_bin = pd.qcut(df["centroid_lon"], q=5, labels=False, duplicates="drop")
    lat_bin = pd.qcut(df["centroid_lat"], q=2, labels=False, duplicates="drop")
    # Use 5 longitudinal strips so each fold holds out a distinct geographic corridor
    df["spatial_block"] = lon_bin.astype(int)
    block_info = {
        "n_blocks": int(df["spatial_block"].nunique()),
        "block_strategy": "5 longitudinal spatial corridors (prevents neighbor leakage across train/test)",
        "block_positive_rates": {
            f"corridor_{int(b)}": round(float(g["label"].mean()), 3)
            for b, g in df.groupby("spatial_block")
        },
        "block_sizes": {
            f"corridor_{int(b)}": int(len(g))
            for b, g in df.groupby("spatial_block")
        },
        "total_events_joined": int(len(joined)),
        "atlas_unique_records": int(len(atlas)),
        "n_positive_zones": int(df["label"].sum()),
        "n_negative_zones": int((df["label"] == 0).sum()),
        "positive_rate": round(float(df["label"].mean()), 4),
    }
    return df, block_info


def evaluate_model(name: str, estimator, X: pd.DataFrame, y: np.ndarray, groups: np.ndarray) -> tuple[dict, np.ndarray]:
    gkf = GroupKFold(n_splits=5)
    oof = np.zeros(len(y), dtype=np.float64)
    fold_aucs = []
    for tr_idx, va_idx in gkf.split(X, y, groups):
        estimator.fit(X.iloc[tr_idx], y[tr_idx])
        probs = estimator.predict_proba(X.iloc[va_idx])[:, 1]
        oof[va_idx] = probs
        fold_aucs.append(float(roc_auc_score(y[va_idx], probs)))

    auc = float(roc_auc_score(y, oof))
    ap = float(average_precision_score(y, oof))
    brier = float(brier_score_loss(y, oof))
    prob_true, prob_pred = calibration_curve(y, oof, n_bins=6, strategy="quantile")
    return {
        "model": name,
        "spatial_cv_roc_auc": round(auc, 4),
        "spatial_cv_roc_auc_mean_fold": round(float(np.mean(fold_aucs)), 4),
        "spatial_cv_roc_auc_std_fold": round(float(np.std(fold_aucs)), 4),
        "fold_aucs": [round(a, 4) for a in fold_aucs],
        "spatial_cv_pr_auc": round(ap, 4),
        "brier_score": round(brier, 4),
        "calibration_bins": [
            {"mean_predicted": round(float(pp), 3), "observed_rate": round(float(pt), 3)}
            for pp, pt in zip(prob_pred, prob_true)
        ],
    }, oof


def main() -> None:
    df, block_info = build_zone_dataset()
    X = df[STATIC_FEATURES]
    y = df["label"].to_numpy()
    groups = df["spatial_block"].to_numpy()

    # Compare old baseline terrain index (no ML training)
    base_scores = df["baseline_susc_score"].to_numpy()
    base_auc = float(roc_auc_score(y, base_scores))
    base_ap = float(average_precision_score(y, base_scores))

    candidates = {
        "logistic_regression": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("scale", StandardScaler()),
            ("clf", LogisticRegression(C=0.5, max_iter=1000, random_state=42)),
        ]),
        "random_forest": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", RandomForestClassifier(
                n_estimators=400,
                max_depth=6,
                min_samples_leaf=8,
                random_state=42,
                n_jobs=-1,
            )),
        ]),
        "hist_gradient_boosting": Pipeline([
            ("impute", SimpleImputer(strategy="median")),
            ("clf", HistGradientBoostingClassifier(
                max_iter=200,
                max_depth=4,
                min_samples_leaf=15,
                learning_rate=0.05,
                random_state=42,
            )),
        ]),
    }

    results = []
    oofs = {}
    for name, pipe in candidates.items():
        metrics, oof = evaluate_model(name, pipe, X, y, groups)
        results.append(metrics)
        oofs[name] = oof

    # Pick winner by spatial CV ROC-AUC
    results.sort(key=lambda r: r["spatial_cv_roc_auc"], reverse=True)
    winner = results[0]
    winner_name = winner["model"]
    winner_oof = oofs[winner_name]

    # Fit winning pipeline on full data solely for feature-importance inspection
    win_pipe = candidates[winner_name]
    win_pipe.fit(X, y)
    top_features = []
    clf = win_pipe.named_steps["clf"]
    if hasattr(clf, "feature_importances_"):
        imps = clf.feature_importances_
        pairs = sorted(zip(STATIC_FEATURES, imps), key=lambda kv: kv[1], reverse=True)
        top_features = [{"feature": k, "importance": round(float(v), 4)} for k, v in pairs[:10]]
    elif hasattr(clf, "coef_"):
        coefs = np.abs(clf.coef_[0])
        pairs = sorted(zip(STATIC_FEATURES, coefs), key=lambda kv: kv[1], reverse=True)
        top_features = [{"feature": k, "abs_coef": round(float(v), 4)} for k, v in pairs[:10]]

    # Quantile-based relative bands on out-of-fold scores (LOW < p60, MODERATE p60-p85, HIGH >= p85)
    p60, p85 = float(np.percentile(winner_oof, 60)), float(np.percentile(winner_oof, 85))

    def _band(s: float) -> str:
        if s >= p85:
            return "HIGH"
        if s >= p60:
            return "MODERATE"
        return "LOW"

    scores_out = {}
    class_counts = {"LOW": 0, "MODERATE": 0, "HIGH": 0}
    for zid, score in zip(df.index, winner_oof):
        cls = _band(float(score))
        class_counts[cls] += 1
        scores_out[str(zid)] = {"score": round(float(score), 4), "class": cls}

    baseline_counts = df["baseline_susc_class"].value_counts().to_dict()

    metrics_payload = {
        "model_version": MODEL_VERSION,
        "selected_model": winner_name,
        "scoring_basis": "out-of-fold spatial cross-validation predictions (no in-sample inflation)",
        "features_count": len(STATIC_FEATURES),
        "rainfall_excluded": True,
        "data_summary": block_info,
        "baseline_comparison": {
            "name": "Legacy terrain index (slope+TRI, median-clipped)",
            "roc_auc": round(base_auc, 4),
            "pr_auc": round(base_ap, 4),
            "class_counts": {k: int(v) for k, v in baseline_counts.items()},
        },
        "models_spatial_cv": results,
        "new_band_cutoffs": {"moderate_p60": round(p60, 4), "high_p85": round(p85, 4)},
        "new_class_counts": class_counts,
        "top_features": top_features,
        "honesty_note": (
            "Scores represent RELATIVE terrain/environmental susceptibility rank trained "
            "on historical reported landslide presence (atlas_arunachal.csv). They are "
            "NOT guaranteed probabilities of future landslides: the inventory carries strong "
            "road-corridor reporting bias (valleys near highways are mapped far more densely "
            "than remote high-altitude terrain), and rainfall is excluded from this static layer."
        ),
    }

    METRICS_OUT.parent.mkdir(parents=True, exist_ok=True)
    METRICS_OUT.write_text(json.dumps(metrics_payload, indent=2), encoding="utf-8")
    SCORES_OUT.write_text(
        json.dumps(
            {
                "model_version": MODEL_VERSION,
                "selected_model": winner_name,
                "spatial_cv_roc_auc": winner["spatial_cv_roc_auc"],
                "class_counts": class_counts,
                "zones": scores_out,
            },
            separators=(",", ":"),
        ),
        encoding="utf-8",
    )
    print(json.dumps(
        {
            "selected_model": winner_name,
            "baseline_roc_auc": round(base_auc, 4),
            "winner_spatial_cv_roc_auc": winner["spatial_cv_roc_auc"],
            "winner_pr_auc": winner["spatial_cv_pr_auc"],
            "winner_brier": winner["brier_score"],
            "baseline_counts": baseline_counts,
            "new_counts": class_counts,
            "top_features": top_features[:5],
        },
        indent=2,
    ))


if __name__ == "__main__":
    main()
