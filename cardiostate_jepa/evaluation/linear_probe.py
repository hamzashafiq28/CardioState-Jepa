
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np

from .metrics import classification_metrics, regression_metrics
from .statistical_tests import bootstrap_ci


def _subsample(n: int, fraction: float, seed: int) -> np.ndarray:
    if fraction >= 1.0:
        return np.arange(n)
    rng = np.random.default_rng(seed)
    k = max(1, int(round(fraction * n)))
    return rng.choice(n, size=k, replace=False)


def linear_probe(
    train: Dict[str, np.ndarray],
    test: Dict[str, np.ndarray],
    *,
    task: str = "classification",
    label_fractions: Optional[List[float]] = None,
    seed: int = 0,
    bootstrap: int = 500,
) -> Dict[str, dict]:
    from sklearn.linear_model import LogisticRegression, Ridge
    from sklearn.preprocessing import StandardScaler

    label_fractions = label_fractions or [0.01, 0.05, 0.10, 0.25, 1.0]
    Xtr, ytr = train["features"], np.asarray(train["labels"]).astype(float)
    Xte, yte = test["features"], np.asarray(test["labels"]).astype(float)
    subj_te = test.get("subjects", np.arange(len(yte)))
    if ytr.ndim > 1 and ytr.shape[1] == 1:
        ytr, yte = ytr.ravel(), yte.ravel()

    results: Dict[str, dict] = {}
    for frac in label_fractions:
        idx = _subsample(len(Xtr), frac, seed)
        scaler = StandardScaler().fit(Xtr[idx])
        Xtr_s, Xte_s = scaler.transform(Xtr[idx]), scaler.transform(Xte)
        if task == "classification":
            ytr_f = ytr[idx]
            if ytr_f.ndim > 1:
                ytr_f, yte_c = ytr_f[:, 0], yte[:, 0]
            else:
                yte_c = yte
            if len(np.unique(ytr_f)) < 2:
                results[f"frac_{frac}"] = {"skipped": "single-class train subset"}
                continue
            clf = LogisticRegression(max_iter=1000, C=1.0).fit(Xtr_s, ytr_f)
            score = clf.predict_proba(Xte_s)[:, 1]
            m = classification_metrics(yte_c, score)
            ci = bootstrap_ci(
                yte_c, score, subj_te,
                lambda a, b: classification_metrics(a, b).get("auroc", float("nan")),
                n_boot=bootstrap, seed=seed,
            )
            m["auroc_ci"] = [ci["ci_low"], ci["ci_high"]]
        else:
            reg = Ridge(alpha=1.0).fit(Xtr_s, ytr[idx])
            pred = reg.predict(Xte_s)
            m = regression_metrics(yte, pred)
            ci = bootstrap_ci(
                yte, pred, subj_te,
                lambda a, b: regression_metrics(a, b)["mae"],
                n_boot=bootstrap, seed=seed,
            )
            m["mae_ci"] = [ci["ci_low"], ci["ci_high"]]
        m["n_train"] = int(len(idx))
        results[f"frac_{frac}"] = m
    return results
