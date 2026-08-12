
from __future__ import annotations

from typing import Dict

import numpy as np


def classification_metrics(y_true: np.ndarray, y_score: np.ndarray) -> Dict[str, float]:
    from sklearn.metrics import (
        average_precision_score,
        balanced_accuracy_score,
        brier_score_loss,
        f1_score,
        roc_auc_score,
    )

    y_true = np.asarray(y_true).ravel()
    y_score = np.asarray(y_score).ravel()
    y_pred = (y_score >= 0.5).astype(int)
    out: Dict[str, float] = {}
    try:
        out["auroc"] = float(roc_auc_score(y_true, y_score))
    except Exception:
        out["auroc"] = float("nan")
    try:
        out["auprc"] = float(average_precision_score(y_true, y_score))
    except Exception:
        out["auprc"] = float("nan")
    try:
        out["balanced_accuracy"] = float(balanced_accuracy_score(y_true, y_pred))
        out["macro_f1"] = float(f1_score(y_true, y_pred, average="macro"))
        out["brier"] = float(brier_score_loss(y_true, np.clip(y_score, 0, 1)))
    except Exception:
        pass
    return out


def regression_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    from scipy.stats import pearsonr, spearmanr

    y_true = np.asarray(y_true, dtype=float).ravel()
    y_pred = np.asarray(y_pred, dtype=float).ravel()
    err = y_pred - y_true
    mae = float(np.mean(np.abs(err)))
    rmse = float(np.sqrt(np.mean(err ** 2)))
    var = float(np.var(y_true))
    r2 = float(1.0 - np.mean(err ** 2) / var) if var > 0 else float("nan")
    out = {"mae": mae, "rmse": rmse, "r2": r2}
    try:
        out["pearson"] = float(pearsonr(y_true, y_pred)[0])
        out["spearman"] = float(spearmanr(y_true, y_pred)[0])
    except Exception:
        pass
    return out
