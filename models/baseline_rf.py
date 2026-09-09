"""
Random Forest baseline model.

Serves as the interpretable performance benchmark against which
TabNet and future deep-learning models are compared.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import joblib
import numpy as np
import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import RF_PARAMS, RANDOM_STATE, MODEL_SAVE_DIR, OUTPUT_DIR

log = logging.getLogger(__name__)

RF_MODEL_PATH    = MODEL_SAVE_DIR / "rf_model.pkl"
RF_SCALER_PATH   = MODEL_SAVE_DIR / "rf_scaler.pkl"
RF_IMPORTANCES_PATH = OUTPUT_DIR / "rf_feature_importances.csv"


def train_rf(
    X_train: np.ndarray,
    y_train: np.ndarray,
    feature_names: list[str],
    save: bool = True,
) -> RandomForestClassifier:
    """
    Train a Random Forest classifier on the training set.

    Args:
        X_train:       Feature matrix [n_samples, n_features].
        y_train:       Binary labels [n_samples].
        feature_names: Column names for feature importance output.
        save:          Persist model to disk.

    Returns:
        Fitted RandomForestClassifier.
    """
    log.info(f"Training Random Forest — {X_train.shape[0]} samples, {X_train.shape[1]} features …")

    rf = RandomForestClassifier(**RF_PARAMS)
    rf.fit(X_train, y_train)

    # Feature importances
    fi_df = pd.DataFrame({
        "feature":    feature_names,
        "importance": rf.feature_importances_,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    log.info("Top-5 RF features:\n" + fi_df.head(5).to_string(index=False))

    if save:
        joblib.dump(rf, RF_MODEL_PATH)
        fi_df.to_csv(RF_IMPORTANCES_PATH, index=False)
        log.info(f"RF saved → {RF_MODEL_PATH}")

    return rf


def predict_rf(
    rf: RandomForestClassifier,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        (y_pred_class, y_pred_proba) — class label and P(landslide).
    """
    proba = rf.predict_proba(X)[:, 1]
    cls   = (proba >= 0.5).astype(int)
    return cls, proba


def load_rf() -> RandomForestClassifier:
    """Load a previously saved RF model."""
    if not RF_MODEL_PATH.exists():
        raise FileNotFoundError(f"No saved RF model at {RF_MODEL_PATH}. Run training first.")
    return joblib.load(RF_MODEL_PATH)


def generate_hazard_grid_rf(
    rf: RandomForestClassifier,
    terrain_feats: dict[str, np.ndarray],
    rain_feats: dict[str, np.ndarray],
    target_date: str,
    dates: list[str],
    feature_names: list[str],
) -> np.ndarray:
    """
    Run RF inference over the full 80×80 grid for a single date.

    Returns:
        2-D probability array [80, 80] — P(landslide) per cell.
    """
    from config import GRID_N_LAT, GRID_N_LON, GRID_LATS, GRID_LONS

    if target_date not in dates:
        raise ValueError(f"Date {target_date} not in feature date list.")

    t    = dates.index(target_date)
    rows = []

    for ilat in range(GRID_N_LAT):
        for ilon in range(GRID_N_LON):
            row = {}
            for name, arr in terrain_feats.items():
                row[name] = float(arr[ilat, ilon])
            for name, arr in rain_feats.items():
                row[name] = float(arr[t, ilat, ilon])
            rows.append(row)

    X_grid = pd.DataFrame(rows)[feature_names].values
    _, proba = predict_rf(rf, X_grid)
    return proba.reshape(GRID_N_LAT, GRID_N_LON)
