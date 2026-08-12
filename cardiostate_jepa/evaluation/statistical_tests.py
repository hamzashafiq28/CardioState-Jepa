
from __future__ import annotations

from typing import Callable, Dict, List, Optional, Tuple

import numpy as np


def _subject_groups(subjects: np.ndarray) -> Dict[str, np.ndarray]:
    groups: Dict[str, List[int]] = {}
    for i, s in enumerate(subjects):
        groups.setdefault(str(s), []).append(i)
    return {k: np.asarray(v) for k, v in groups.items()}


def bootstrap_ci(
    y_true: np.ndarray,
    y_pred: np.ndarray,
    subjects: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 1000,
    alpha: float = 0.05,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    groups = _subject_groups(subjects)
    keys = list(groups.keys())
    point = float(metric_fn(y_true, y_pred))
    stats = []
    for _ in range(n_boot):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[c]] for c in chosen])
        try:
            stats.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    stats = np.asarray(stats, dtype=float)
    lo = float(np.nanpercentile(stats, 100 * alpha / 2)) if stats.size else float("nan")
    hi = float(np.nanpercentile(stats, 100 * (1 - alpha / 2))) if stats.size else float("nan")
    return {"point": point, "ci_low": lo, "ci_high": hi, "n_subjects": len(keys)}


def paired_bootstrap_diff(
    y_true: np.ndarray,
    pred_a: np.ndarray,
    pred_b: np.ndarray,
    subjects: np.ndarray,
    metric_fn: Callable[[np.ndarray, np.ndarray], float],
    *,
    n_boot: int = 1000,
    seed: int = 0,
) -> Dict[str, float]:
    rng = np.random.default_rng(seed)
    groups = _subject_groups(subjects)
    keys = list(groups.keys())
    diffs = []
    for _ in range(n_boot):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[c]] for c in chosen])
        try:
            diffs.append(metric_fn(y_true[idx], pred_a[idx]) - metric_fn(y_true[idx], pred_b[idx]))
        except Exception:
            continue
    diffs = np.asarray(diffs, dtype=float)
    point = float(metric_fn(y_true, pred_a) - metric_fn(y_true, pred_b))
    p = float(2 * min((diffs > 0).mean(), (diffs < 0).mean())) if diffs.size else float("nan")
    return {
        "diff": point,
        "ci_low": float(np.nanpercentile(diffs, 2.5)) if diffs.size else float("nan"),
        "ci_high": float(np.nanpercentile(diffs, 97.5)) if diffs.size else float("nan"),
        "p_value": p,
    }


def aggregate_seeds(values: List[float]) -> Dict[str, float]:
    arr = np.asarray(values, dtype=float)
    return {
        "mean": float(np.nanmean(arr)) if arr.size else float("nan"),
        "std": float(np.nanstd(arr)) if arr.size else float("nan"),
        "n": int(arr.size),
    }


def benjamini_hochberg(pvalues: List[float], alpha: float = 0.05) -> List[bool]:
    p = np.asarray(pvalues, dtype=float)
    n = len(p)
    order = np.argsort(p)
    thresh = alpha * (np.arange(1, n + 1) / n)
    passed = p[order] <= thresh
    cutoff = np.max(np.where(passed)[0]) if passed.any() else -1
    out = np.zeros(n, dtype=bool)
    if cutoff >= 0:
        out[order[: cutoff + 1]] = True
    return out.tolist()
