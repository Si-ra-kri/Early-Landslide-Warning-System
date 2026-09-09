"""
Evaluation metrics for the landslide prediction prototype.

Metrics:
  - ROC-AUC
  - POD  (Probability of Detection = Recall)
  - FAR  (False Alarm Ratio = 1 - Precision)
  - CSI  (Critical Success Index)
  - Confusion matrix
  - Feature importances comparison (RF vs TabNet)
"""

from __future__ import annotations

import json
import logging
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (
    roc_auc_score, roc_curve, confusion_matrix,
    precision_score, recall_score, f1_score, average_precision_score,
)

import sys
sys.path.insert(0, str(Path(__file__).parents[1]))
from config import DETECTION_THRESHOLD, OUTPUT_DIR

log = logging.getLogger(__name__)

METRICS_PATH = OUTPUT_DIR / "validation_metrics.json"
PLOTS_DIR    = OUTPUT_DIR / "plots"
PLOTS_DIR.mkdir(parents=True, exist_ok=True)


# ─── Core Metrics ────────────────────────────────────────────────────────────

def compute_metrics(
    y_true: np.ndarray,
    y_proba: np.ndarray,
    threshold: float = DETECTION_THRESHOLD,
    model_name: str = "Model",
) -> dict:
    """
    Compute POD, FAR, AUC, CSI, F1 for binary landslide classification.

    Terminology:
      POD = TP / (TP + FN)   — What fraction of events were caught?
      FAR = FP / (TP + FP)   — What fraction of alerts were false?
      CSI = TP / (TP + FP + FN) — Combined score (higher is better)
      AUC — Overall discrimination (threshold-independent)

    Args:
        y_true:     Binary ground truth [n].
        y_proba:    Predicted probabilities P(landslide) [n].
        threshold:  Decision boundary (default 0.5).
        model_name: Label for logging.

    Returns:
        Dictionary of metric name → value.
    """
    y_pred = (y_proba >= threshold).astype(int)
    tn, fp, fn, tp = confusion_matrix(y_true, y_pred, labels=[0, 1]).ravel()

    pod = tp / max(tp + fn, 1)                        # Recall
    far = fp / max(tp + fp, 1)                        # 1 - Precision
    csi = tp / max(tp + fp + fn, 1)
    auc = roc_auc_score(y_true, y_proba)
    ap  = average_precision_score(y_true, y_proba)    # PR-AUC (better for imbalanced)
    f1  = f1_score(y_true, y_pred, zero_division=0)

    metrics = {
        "model":     model_name,
        "n_events":  int(tp + fn),
        "n_total":   int(len(y_true)),
        "AUC":       round(auc, 4),
        "PR_AUC":    round(ap, 4),
        "POD":       round(pod, 4),
        "FAR":       round(far, 4),
        "CSI":       round(csi, 4),
        "F1":        round(f1, 4),
        "TP":        int(tp), "FP": int(fp), "TN": int(tn), "FN": int(fn),
        "threshold": threshold,
    }

    log.info(
        f"\n{'='*50}\n{model_name} Performance\n{'='*50}\n"
        f"  AUC:  {auc:.4f}  |  PR-AUC: {ap:.4f}\n"
        f"  POD:  {pod:.4f}  |  FAR:    {far:.4f}  |  CSI: {csi:.4f}\n"
        f"  F1:   {f1:.4f}   |  TP={tp}, FP={fp}, TN={tn}, FN={fn}\n"
    )
    return metrics


def save_metrics(all_metrics: list[dict]) -> None:
    """Save list of metric dicts to JSON."""
    with open(METRICS_PATH, "w") as f:
        json.dump(all_metrics, f, indent=2)
    log.info(f"Metrics saved → {METRICS_PATH}")


# ─── ROC Curve ───────────────────────────────────────────────────────────────

def plot_roc_curves(
    results: list[tuple[str, np.ndarray, np.ndarray]],
    save: bool = True,
) -> None:
    """
    Plot ROC curves for multiple models.

    Args:
        results: List of (model_name, y_true, y_proba) tuples.
    """
    fig, ax = plt.subplots(figsize=(7, 6))
    colors  = ["#3b82f6", "#f59e0b", "#10b981", "#ef4444"]

    for i, (name, y_true, y_proba) in enumerate(results):
        fpr, tpr, _ = roc_curve(y_true, y_proba)
        auc         = roc_auc_score(y_true, y_proba)
        ax.plot(fpr, tpr, color=colors[i % len(colors)],
                lw=2, label=f"{name}  (AUC = {auc:.3f})")

    ax.plot([0, 1], [0, 1], "k--", lw=1, alpha=0.5)
    ax.set_xlabel("False Alarm Ratio (FAR)")
    ax.set_ylabel("Probability of Detection (POD)")
    ax.set_title("ROC Curves — Landslide Detection")
    ax.legend(loc="lower right")
    ax.set_xlim(0, 1); ax.set_ylim(0, 1)
    ax.grid(alpha=0.3)
    plt.tight_layout()

    if save:
        path = PLOTS_DIR / "roc_curves.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        log.info(f"ROC plot → {path}")
    plt.close()


# ─── Feature Importance Comparison ──────────────────────────────────────────

def plot_feature_importances(
    rf_importances: pd.DataFrame | None,
    tabnet_importances: pd.DataFrame | None,
    top_n: int = 15,
    save: bool = True,
) -> None:
    """
    Side-by-side or single-panel feature importance bar chart.
    """
    frames = []
    if rf_importances is not None:
        rf_top = rf_importances.head(top_n).copy()
        rf_top["model"] = "Random Forest"
        frames.append(rf_top)
    if tabnet_importances is not None:
        tn_top = tabnet_importances.head(top_n).copy()
        tn_top["model"] = "TabNet"
        frames.append(tn_top)

    if not frames:
        return

    fig, axes = plt.subplots(1, len(frames), figsize=(8 * len(frames), 7))
    if len(frames) == 1:
        axes = [axes]

    colors_map = {"Random Forest": "#3b82f6", "TabNet": "#f59e0b"}

    for ax, df in zip(axes, frames):
        model = df["model"].iloc[0]
        df_s  = df.sort_values("importance")
        ax.barh(df_s["feature"], df_s["importance"],
                color=colors_map.get(model, "steelblue"))
        ax.set_xlabel("Importance")
        ax.set_title(f"{model} — Feature Importances")
        ax.grid(axis="x", alpha=0.3)

    plt.tight_layout()
    if save:
        path = PLOTS_DIR / "feature_importances.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        log.info(f"Feature importance plot → {path}")
    plt.close()


# ─── Confusion Matrix ────────────────────────────────────────────────────────

def plot_confusion_matrix(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    model_name: str = "Model",
    save: bool = True,
) -> None:
    """Simple confusion matrix heatmap."""
    import seaborn as sns
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(5, 4))
    sns.heatmap(
        cm, annot=True, fmt="d", cmap="Blues", ax=ax,
        xticklabels=["No Landslide", "Landslide"],
        yticklabels=["No Landslide", "Landslide"],
    )
    ax.set_xlabel("Predicted"); ax.set_ylabel("Actual")
    ax.set_title(f"Confusion Matrix — {model_name}")
    plt.tight_layout()

    if save:
        path = PLOTS_DIR / f"confusion_{model_name.lower().replace(' ','_')}.png"
        plt.savefig(path, dpi=150, bbox_inches="tight")
        log.info(f"Confusion matrix → {path}")
    plt.close()
