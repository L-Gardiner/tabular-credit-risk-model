"""Evaluation metrics and diagnostic plots.

Pure functions over (y_true, predicted-probability) arrays so they can be reused
across the baseline, the main model and the tests. Plotting is matplotlib-only and
writes PNGs into ``docs/img`` for the README.
"""

from __future__ import annotations

from pathlib import Path

import matplotlib

matplotlib.use("Agg")  # headless backend; safe in CI and notebooks
import matplotlib.pyplot as plt
import numpy as np
from matplotlib.figure import Figure
from numpy.typing import ArrayLike
from sklearn.calibration import calibration_curve
from sklearn.metrics import (
    average_precision_score,
    brier_score_loss,
    confusion_matrix,
    precision_recall_curve,
    roc_auc_score,
    roc_curve,
)


def compute_metrics(
    y_true: ArrayLike, y_proba: ArrayLike, threshold: float = 0.5
) -> dict[str, float | list[list[int]]]:
    """Return the headline metrics for a probabilistic classifier."""
    y_true = np.asarray(y_true)
    y_proba = np.asarray(y_proba)
    y_pred = (y_proba >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    tn, fp, fn, tp = cm.ravel()
    return {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "pr_auc": float(average_precision_score(y_true, y_proba)),
        "brier": float(brier_score_loss(y_true, y_proba)),
        "threshold": float(threshold),
        "precision": float(tp / (tp + fp)) if (tp + fp) else 0.0,
        "recall": float(tp / (tp + fn)) if (tp + fn) else 0.0,
        "confusion_matrix": cm.astype(int).tolist(),
    }


def plot_roc(y_true: ArrayLike, y_proba: ArrayLike, path: str | Path) -> Path:
    fpr, tpr, _ = roc_curve(y_true, y_proba)
    auc = roc_auc_score(y_true, y_proba)
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(fpr, tpr, label=f"ROC (AUC = {auc:.3f})")
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="chance")
    ax.set(xlabel="False positive rate", ylabel="True positive rate", title="ROC curve")
    ax.legend(loc="lower right")
    return _save(fig, path)


def plot_pr(y_true: ArrayLike, y_proba: ArrayLike, path: str | Path) -> Path:
    precision, recall, _ = precision_recall_curve(y_true, y_proba)
    ap = average_precision_score(y_true, y_proba)
    base_rate = float(np.mean(np.asarray(y_true)))
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot(recall, precision, label=f"PR (AP = {ap:.3f})")
    ax.axhline(base_rate, ls="--", color="k", alpha=0.4, label=f"base rate = {base_rate:.2f}")
    ax.set(xlabel="Recall", ylabel="Precision", title="Precision-Recall curve")
    ax.legend(loc="upper right")
    return _save(fig, path)


def plot_confusion(
    y_true: ArrayLike, y_proba: ArrayLike, path: str | Path, threshold: float = 0.5
) -> Path:
    y_pred = (np.asarray(y_proba) >= threshold).astype(int)
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    fig, ax = plt.subplots(figsize=(4.5, 4.5))
    ax.imshow(cm, cmap="Blues")
    labels = ["good (0)", "default (1)"]
    ax.set(
        xticks=[0, 1],
        yticks=[0, 1],
        xticklabels=labels,
        yticklabels=labels,
        xlabel="Predicted",
        ylabel="Actual",
        title=f"Confusion matrix @ {threshold:.2f}",
    )
    for i in range(2):
        for j in range(2):
            ax.text(j, i, str(cm[i, j]), ha="center", va="center", fontsize=14)
    return _save(fig, path)


def plot_calibration(
    y_true: ArrayLike, y_proba: ArrayLike, path: str | Path, n_bins: int = 10
) -> Path:
    frac_pos, mean_pred = calibration_curve(y_true, y_proba, n_bins=n_bins, strategy="quantile")
    fig, ax = plt.subplots(figsize=(5, 5))
    ax.plot([0, 1], [0, 1], "k--", alpha=0.4, label="perfectly calibrated")
    ax.plot(mean_pred, frac_pos, "o-", label="model")
    ax.set(
        xlabel="Mean predicted probability",
        ylabel="Observed default rate",
        title="Calibration curve",
    )
    ax.legend(loc="upper left")
    return _save(fig, path)


def _save(fig: Figure, path: str | Path) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(path, dpi=120)
    plt.close(fig)
    return path
