
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Sequence

import numpy as np

from .papagei_probe import papagei_eval


def _few_shot_subset(X: np.ndarray, y: np.ndarray, fraction: float, seed: int,
                     regression: bool):
    rng = np.random.RandomState(seed)
    n = len(y)
    if regression:
        k = max(2, int(round(fraction * n)))
        idx = rng.choice(n, size=min(k, n), replace=False)
        return X[idx], y[idx]
    keep: List[int] = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        k = max(1, int(round(fraction * ci.size)))
        keep.extend(rng.choice(ci, size=min(k, ci.size), replace=False).tolist())
    idx = np.asarray(sorted(keep))
    return X[idx], y[idx]


def _safe_cv(y: np.ndarray, regression: bool, cv_full: int = 4):
    if regression:
        n = len(y)
        if n < 4:
            return 2 if n >= 4 else (2 if n >= 2 else None)
        return min(cv_full, max(2, n // 2))
    _, counts = np.unique(y, return_counts=True)
    if counts.size < 2:
        return None
    m = int(counts.min())
    if m < 2:
        return None
    return min(cv_full, m)


def _default_metric(regression: bool, y: np.ndarray) -> str:
    if regression:
        return "mae"
    return "macro_auroc" if len(np.unique(y)) > 2 else "auroc"


def _bootstrap_train(X: np.ndarray, y: np.ndarray, seed: int, regression: bool):
    rng = np.random.RandomState(seed)
    n = len(y)
    if regression:
        idx = rng.randint(0, n, size=n)
        return X[idx], y[idx]
    keep: List[int] = []
    for c in np.unique(y):
        ci = np.where(y == c)[0]
        keep.extend(rng.choice(ci, size=ci.size, replace=True).tolist())
    idx = np.asarray(keep)
    return X[idx], y[idx]


def run_fewshot(Xtr: np.ndarray, ytr: np.ndarray, Xte: np.ndarray, yte: np.ndarray,
                *, regression: bool, shots: Sequence[float], seeds: Sequence[int],
                cv_full: int = 4, full_seeds: Sequence[int] | None = None) -> List[Dict]:
    out: List[Dict] = []
    ytr = np.asarray(ytr).ravel()
    yte = np.asarray(yte).ravel()
    for s in shots:
        if s >= 1.0:
            if full_seeds:
                vals: List[float] = []
                metric = _default_metric(regression, yte)
                metric_lists: Dict[str, List[float]] = {}
                for sd in full_seeds:
                    Xs, ys = _bootstrap_train(Xtr, ytr, sd, regression)
                    cv = _safe_cv(ys, regression, cv_full)
                    if cv is None:
                        continue
                    try:
                        res = papagei_eval(Xs, ys, Xte, yte, regression=regression, cv=cv, seed=sd)
                    except Exception:
                        continue
                    if not np.isfinite(res["value"]):
                        continue
                    vals.append(float(res["value"]))
                    metric = res["metric"]
                    for k, v in res.get("metrics", {}).items():
                        if v is not None and np.isfinite(v):
                            metric_lists.setdefault(k, []).append(float(v))
                if vals:
                    out.append({
                        "shot": 1.0, "metric": metric, "value": float(np.mean(vals)),
                        "std": float(np.std(vals)), "ci_low": None, "ci_high": None,
                        "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_seeds": len(vals),
                        "metrics": {k: float(np.mean(v)) for k, v in metric_lists.items()},
                        "metrics_std": {k: float(np.std(v)) for k, v in metric_lists.items()},
                        "seed_values": [round(v, 4) for v in vals],
                    })
                    continue
            res = papagei_eval(Xtr, ytr, Xte, yte, regression=regression, cv=cv_full)
            out.append({
                "shot": 1.0, "metric": res["metric"], "value": float(res["value"]),
                "std": None, "ci_low": float(res["ci_low"]), "ci_high": float(res["ci_high"]),
                "n_train": int(len(ytr)), "n_test": int(len(yte)), "n_seeds": 1,
                "metrics": res.get("metrics", {}), "metrics_std": {},
                "best_params": res.get("best_params"),
            })
            continue
        vals: List[float] = []
        metric = _default_metric(regression, yte)
        metric_lists: Dict[str, List[float]] = {}
        for sd in seeds:
            Xs, ys = _few_shot_subset(Xtr, ytr, s, sd, regression)
            cv = _safe_cv(ys, regression, cv_full)
            if cv is None:
                continue
            try:
                res = papagei_eval(Xs, ys, Xte, yte, regression=regression, cv=cv)
            except Exception:
                continue
            if not np.isfinite(res["value"]):
                continue
            vals.append(float(res["value"]))
            metric = res["metric"]
            for k, v in res.get("metrics", {}).items():
                if v is not None and np.isfinite(v):
                    metric_lists.setdefault(k, []).append(float(v))
        if vals:
            out.append({
                "shot": float(s), "metric": metric, "value": float(np.mean(vals)),
                "std": float(np.std(vals)), "ci_low": None, "ci_high": None,
                "n_train": int(round(s * len(ytr))), "n_test": int(len(yte)),
                "n_seeds": len(vals),
                "metrics": {k: float(np.mean(v)) for k, v in metric_lists.items()},
                "metrics_std": {k: float(np.std(v)) for k, v in metric_lists.items()},
                "seed_values": [round(v, 4) for v in vals],
            })
        else:
            out.append({
                "shot": float(s), "metric": _default_metric(regression, yte),
                "value": float("nan"), "std": None, "ci_low": None, "ci_high": None,
                "n_train": int(round(s * len(ytr))), "n_test": int(len(yte)),
                "n_seeds": 0, "metrics": {}, "metrics_std": {},
                "reason": "insufficient samples for this budget",
            })
    return out


def fmt_shot(r: Dict) -> str:
    v = r.get("value")
    if v is None or (isinstance(v, float) and not np.isfinite(v)):
        return "n/a"
    if r.get("std") is not None:
        return f"{v:.4f}±{r['std']:.4f}"
    if r.get("ci_low") is not None:
        return f"{v:.4f} CI[{r['ci_low']:.3f}-{r['ci_high']:.3f}]"
    return f"{v:.4f}"


def write_shots(dst: str | Path, base: Dict, shots: Sequence[Dict]) -> None:
    dst_path = Path(dst)
    root = dst_path.parent
    model = base.get("model", "model")
    for r in shots:
        row = {**base, **r}
        tag = f"shot{r['shot']:g}".replace(".", "p")
        sub = root / tag / "metrics.json"
        sub.parent.mkdir(parents=True, exist_ok=True)
        sub.write_text(json.dumps(row, indent=2, default=str))
        print(f"[{model}] {base.get('dataset')}/{base.get('task')} "
              f"shot={r['shot']:g}: {r['metric']}={fmt_shot(r)}  -> {sub}")
    root.mkdir(parents=True, exist_ok=True)
    dst_path.write_text(json.dumps({**base, "results": list(shots)}, indent=2, default=str))
