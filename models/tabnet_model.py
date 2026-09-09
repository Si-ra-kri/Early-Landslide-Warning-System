"""
TabNet model — primary prediction model.

TabNet uses sequential attention to select features at each decision step,
providing instance-level interpretability (attention masks) alongside
strong performance on small tabular datasets.

Self-supervised pre-training on unlabelled grid cells is supported to
compensate for sparse positive labels.
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import numpy as np
import pandas as pd
import torch

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import TABNET_PARAMS, RANDOM_STATE, MODEL_SAVE_DIR, OUTPUT_DIR

log = logging.getLogger(__name__)

TABNET_MODEL_DIR     = MODEL_SAVE_DIR / "tabnet"
TABNET_IMPORTANCES   = OUTPUT_DIR / "tabnet_feature_importances.csv"


def _get_tabnet_cls():
    """Lazy import to avoid hard failure if pytorch-tabnet is not installed."""
    try:
        from pytorch_tabnet.tab_model import TabNetClassifier
        return TabNetClassifier
    except ImportError:
        raise ImportError(
            "pytorch-tabnet is not installed. Run: pip install pytorch-tabnet"
        )


def train_tabnet(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_val: np.ndarray,
    y_val: np.ndarray,
    feature_names: list[str],
    pretrain: bool = True,
    X_unlabelled: np.ndarray | None = None,
    save: bool = True,
) -> object:
    """
    Train TabNet on the labelled dataset.

    Args:
        X_train:       [n_train, n_features] float32.
        y_train:       [n_train] int (0/1).
        X_val:         [n_val, n_features] float32.
        y_val:         [n_val] int (0/1).
        feature_names: For logging/output.
        pretrain:      If True, run self-supervised pre-training first.
        X_unlabelled:  Unlabelled samples for pre-training (all grid cells).
                       If None, uses X_train as pre-training data.
        save:          Persist model to disk.

    Returns:
        Fitted TabNetClassifier.
    """
    TabNetClassifier = _get_tabnet_cls()

    # Class weights to handle imbalance
    pos_weight = float((y_train == 0).sum() / max((y_train == 1).sum(), 1))
    log.info(f"TabNet — pos_weight={pos_weight:.2f} (class imbalance correction)")

    params = {k: v for k, v in TABNET_PARAMS.items()
              if k not in ("max_epochs", "patience", "batch_size", "virtual_batch_size")}

    model = TabNetClassifier(
        **params,
        seed=RANDOM_STATE,
        verbose=1,
        device_name="cuda" if torch.cuda.is_available() else "cpu",
    )

    # ── Self-supervised pre-training ────────────────────────────────────────
    if pretrain:
        from pytorch_tabnet.pretraining import TabNetPretrainer
        X_pt = X_unlabelled if X_unlabelled is not None else X_train
        log.info(f"Pre-training TabNet on {len(X_pt)} unlabelled cells …")
        pretrainer = TabNetPretrainer(
            n_d=TABNET_PARAMS["n_d"],
            n_a=TABNET_PARAMS["n_a"],
            n_steps=TABNET_PARAMS["n_steps"],
            gamma=TABNET_PARAMS["gamma"],
            seed=RANDOM_STATE,
            verbose=0,
            device_name=model.device_name,
        )
        pretrainer.fit(
            X_train=X_pt.astype(np.float32),
            eval_set=[X_val.astype(np.float32)],
            max_epochs=50,
            patience=10,
            batch_size=TABNET_PARAMS["batch_size"],
            virtual_batch_size=TABNET_PARAMS["virtual_batch_size"],
            pretraining_ratio=0.8,
        )
        log.info("Pre-training complete. Fine-tuning on labelled data …")
        model.fit(
            X_train=X_train.astype(np.float32),
            y_train=y_train,
            eval_set=[(X_val.astype(np.float32), y_val)],
            eval_metric=["auc"],
            max_epochs=TABNET_PARAMS["max_epochs"],
            patience=TABNET_PARAMS["patience"],
            batch_size=TABNET_PARAMS["batch_size"],
            virtual_batch_size=TABNET_PARAMS["virtual_batch_size"],
            weights=1,   # auto handles class imbalance
            from_unsupervised=pretrainer,
        )
    else:
        model.fit(
            X_train=X_train.astype(np.float32),
            y_train=y_train,
            eval_set=[(X_val.astype(np.float32), y_val)],
            eval_metric=["auc"],
            max_epochs=TABNET_PARAMS["max_epochs"],
            patience=TABNET_PARAMS["patience"],
            batch_size=TABNET_PARAMS["batch_size"],
            virtual_batch_size=TABNET_PARAMS["virtual_batch_size"],
            weights=1,
        )

    # Feature importances
    fi = model.feature_importances_
    fi_df = pd.DataFrame({
        "feature": feature_names,
        "importance": fi,
    }).sort_values("importance", ascending=False).reset_index(drop=True)
    log.info("Top-5 TabNet features:\n" + fi_df.head(5).to_string(index=False))

    if save:
        TABNET_MODEL_DIR.mkdir(parents=True, exist_ok=True)
        model.save_model(str(TABNET_MODEL_DIR / "tabnet"))
        fi_df.to_csv(TABNET_IMPORTANCES, index=False)
        log.info(f"TabNet saved → {TABNET_MODEL_DIR}")

    return model


def predict_tabnet(
    model,
    X: np.ndarray,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Returns:
        (y_pred_class, y_pred_proba) — class and P(landslide).
    """
    proba = model.predict_proba(X.astype(np.float32))[:, 1]
    cls   = (proba >= 0.5).astype(int)
    return cls, proba


def load_tabnet():
    """Load a previously saved TabNet model."""
    TabNetClassifier = _get_tabnet_cls()
    model = TabNetClassifier()
    path  = str(TABNET_MODEL_DIR / "tabnet")
    if not (TABNET_MODEL_DIR / "tabnet.zip").exists():
        raise FileNotFoundError(f"No saved TabNet at {path}. Run training first.")
    model.load_model(path + ".zip")
    return model


def generate_hazard_grid_tabnet(
    model,
    terrain_feats: dict[str, np.ndarray],
    rain_feats: dict[str, np.ndarray],
    target_date: str,
    dates: list[str],
    feature_names: list[str],
) -> np.ndarray:
    """
    Run TabNet inference over full 80×80 grid for a single date.

    Returns:
        2-D probability array [80, 80] — P(landslide) per cell.
    """
    from config import GRID_N_LAT, GRID_N_LON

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

    X_grid = pd.DataFrame(rows)[feature_names].values.astype(np.float32)
    _, proba = predict_tabnet(model, X_grid)
    return proba.reshape(GRID_N_LAT, GRID_N_LON)
