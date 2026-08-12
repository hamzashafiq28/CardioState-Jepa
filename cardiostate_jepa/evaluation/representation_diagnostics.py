
from __future__ import annotations

from typing import Dict, List, Optional

import numpy as np


def effective_rank(features: np.ndarray) -> float:
    x = features - features.mean(0, keepdims=True)
    cov = np.cov(x, rowvar=False)
    eig = np.linalg.eigvalsh(cov)
    eig = np.clip(eig, 0, None)
    s = eig.sum()
    if s <= 0:
        return 0.0
    p = eig / s
    p = p[p > 0]
    return float(np.exp(-(p * np.log(p)).sum()))


def covariance_diagnostics(features: np.ndarray) -> Dict[str, float]:
    x = features - features.mean(0, keepdims=True)
    cov = np.cov(x, rowvar=False)
    d = cov.shape[0]
    off = cov - np.diag(np.diag(cov))
    return {
        "effective_rank": effective_rank(features),
        "mean_dim_variance": float(np.mean(np.diag(cov))),
        "off_diag_energy": float(np.sum(off ** 2) / max(d, 1)),
    }


def cross_covariance(shared: np.ndarray, private: np.ndarray) -> float:
    s = shared - shared.mean(0, keepdims=True)
    p = private - private.mean(0, keepdims=True)
    n = s.shape[0]
    cross = (s.T @ p) / max(n, 1)
    return float(np.sum(cross ** 2))


def linear_cka(x: np.ndarray, y: np.ndarray) -> float:
    x = x - x.mean(0, keepdims=True)
    y = y - y.mean(0, keepdims=True)
    hsic = np.linalg.norm(x.T @ y) ** 2
    nx = np.linalg.norm(x.T @ x)
    ny = np.linalg.norm(y.T @ y)
    return float(hsic / (nx * ny)) if nx > 0 and ny > 0 else 0.0


def probe_attribute(features: np.ndarray, labels: np.ndarray) -> float:
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import balanced_accuracy_score
    from sklearn.model_selection import train_test_split

    if len(np.unique(labels)) < 2:
        return float("nan")
    Xtr, Xte, ytr, yte = train_test_split(features, labels, test_size=0.3, random_state=0, stratify=labels)
    clf = LogisticRegression(max_iter=500).fit(Xtr, ytr)
    return float(balanced_accuracy_score(yte, clf.predict(Xte)))


def procrustes_r2(true_latent: np.ndarray, recovered: np.ndarray) -> float:
    from scipy.linalg import orthogonal_procrustes

    a = true_latent - true_latent.mean(0, keepdims=True)
    b = recovered - recovered.mean(0, keepdims=True)
    d = min(a.shape[1], b.shape[1])
    a, b = a[:, :d], b[:, :d]
    R, _ = orthogonal_procrustes(b, a)
    pred = b @ R
    ss_res = np.sum((a - pred) ** 2)
    ss_tot = np.sum(a ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
