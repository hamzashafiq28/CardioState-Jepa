
from __future__ import annotations

from typing import Dict

import numpy as np

from .metrics import classification_metrics, regression_metrics


def _fit_head(X, y, task: str):
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X)
    Xs = scaler.transform(X)
    if task == "classification":
        head = LogisticRegression(max_iter=1000).fit(Xs, y)
    else:
        head = Ridge(alpha=1.0).fit(Xs, y)
    return head, scaler


def _score(head, scaler, X, y, task: str) -> Dict[str, float]:
    Xs = scaler.transform(X)
    if task == "classification":
        return classification_metrics(y, head.predict_proba(Xs)[:, 1])
    return regression_metrics(y, head.predict(Xs))


def cross_modal_transfer(
    source: Dict[str, np.ndarray],
    target: Dict[str, np.ndarray],
    *,
    task: str = "classification",
    primary_metric: str = "auroc",
) -> Dict[str, float]:
    Xs, ys = source["features"], np.asarray(source["labels"]).ravel()
    Xt, yt = target["features"], np.asarray(target["labels"]).ravel()

    src_head, src_scaler = _fit_head(Xs, ys, task)
    transferred = _score(src_head, src_scaler, Xt, yt, task)

    tgt_head, tgt_scaler = _fit_head(Xt, yt, task)
    oracle = _score(tgt_head, tgt_scaler, Xt, yt, task)

    pm = primary_metric if task == "classification" else "mae"
    gap = oracle.get(pm, float("nan")) - transferred.get(pm, float("nan"))
    return {
        f"transferred_{pm}": transferred.get(pm, float("nan")),
        f"oracle_{pm}": oracle.get(pm, float("nan")),
        "transfer_gap": float(gap),
    }
