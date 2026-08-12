
from __future__ import annotations

import warnings
from typing import Dict, Tuple

import numpy as np

def _silence_sklearn() -> None:
    warnings.filterwarnings("ignore", category=FutureWarning)
    warnings.filterwarnings("ignore", category=UserWarning)
    try:
        from sklearn.exceptions import ConvergenceWarning, FitFailedWarning
        warnings.filterwarnings("ignore", category=FitFailedWarning)
        warnings.filterwarnings("ignore", category=ConvergenceWarning)
    except Exception:
        pass


def aggregate_by_subject(X: np.ndarray, y: np.ndarray, subjects: np.ndarray) -> Tuple[np.ndarray, np.ndarray]:
    uniq = {}
    for i, s in enumerate(subjects):
        uniq.setdefault(str(s), []).append(i)
    Xs, ys = [], []
    for idxs in uniq.values():
        Xs.append(X[idxs].mean(axis=0))
        ys.append(y[idxs[0]])
    return np.asarray(Xs), np.asarray(ys)


def _bootstrap_ci(y_test, y_pred, metric_func, num_bootstrap_samples=500, confidence_level=0.95):
    from sklearn.utils import resample

    stats = []
    for _ in range(num_bootstrap_samples):
        yt, yp = resample(y_test, y_pred)
        try:
            stats.append(metric_func(yt, yp))
        except Exception:
            continue
    if not stats:
        return float("nan"), float("nan")
    lo = float(np.percentile(stats, (1 - confidence_level) / 2 * 100))
    hi = float(np.percentile(stats, (1 + confidence_level) / 2 * 100))
    return lo, hi


def _cv_arg(cv: int, seed, *, stratified: bool):
    if seed is None:
        return cv
    from sklearn.model_selection import KFold, StratifiedKFold
    maker = StratifiedKFold if stratified else KFold
    return maker(n_splits=cv, shuffle=True, random_state=int(seed))


def papagei_classification(X_train, y_train, X_test, y_test, *, cv: int = 4, seed=None) -> Dict:
    _silence_sklearn()
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    param_grid = {"penalty": ["l1", "l2"], "C": [0.01, 0.1, 1, 10, 100],
                  "solver": ["lbfgs"], "max_iter": [100, 200]}
    est = LogisticRegression(random_state=seed) if seed is not None else LogisticRegression()
    gs = GridSearchCV(est, param_grid, cv=_cv_arg(cv, seed, stratified=True), scoring="accuracy",
                      n_jobs=1, error_score=np.nan)
    gs.fit(X_train, np.asarray(y_train).ravel())
    proba = gs.predict_proba(X_test)[:, 1]
    pred = gs.predict(X_test)
    yt = np.asarray(y_test).ravel()
    auc_lo, auc_hi = _bootstrap_ci(yt, proba, roc_auc_score)
    auroc = float(roc_auc_score(yt, proba))
    acc = float(accuracy_score(yt, pred))
    f1 = float(f1_score(yt, pred))
    return {
        "metric": "auroc", "value": auroc, "ci_low": auc_lo, "ci_high": auc_hi,
        "acc": acc, "f1": f1, "best_params": gs.best_params_, "n_test": int(len(yt)),
        "metrics": {"auroc": auroc, "acc": acc, "f1": f1},
    }


def papagei_multiclass(X_train, y_train, X_test, y_test, *, cv: int = 4, seed=None) -> Dict:
    _silence_sklearn()
    """Multi-class linear probe (DaLiA activity, WESAD affect): LogisticRegression
    over C, macro one-vs-rest AUROC + macro-F1, with a bootstrap CI on macro-AUROC."""
    from sklearn.linear_model import LogisticRegression
    from sklearn.metrics import accuracy_score, f1_score, roc_auc_score
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    grid = {"C": [0.01, 0.1, 1, 10, 100], "max_iter": [200]}
    est = LogisticRegression(random_state=seed) if seed is not None else LogisticRegression()
    gs = GridSearchCV(est, grid, cv=_cv_arg(cv, seed, stratified=True), scoring="accuracy", n_jobs=1, error_score=np.nan)
    yt_tr = np.asarray(y_train).ravel().astype(int)
    gs.fit(X_train, yt_tr)
    proba = gs.predict_proba(X_test)
    pred = gs.predict(X_test)
    yt = np.asarray(y_test).ravel().astype(int)
    classes = gs.best_estimator_.classes_

    def _macro_auc(yy, pp):
        return roc_auc_score(yy, pp, multi_class="ovr", average="macro", labels=classes)

    rng = np.random.default_rng(0)
    stats = []
    for _ in range(500):
        idx = rng.integers(0, yt.size, size=yt.size)
        try:
            stats.append(_macro_auc(yt[idx], proba[idx]))
        except Exception:
            continue
    lo = float(np.percentile(stats, 2.5)) if stats else float("nan")
    hi = float(np.percentile(stats, 97.5)) if stats else float("nan")
    try:
        val = float(_macro_auc(yt, proba))
    except Exception:
        val = float("nan")
    acc = float(accuracy_score(yt, pred))
    f1 = float(f1_score(yt, pred, average="macro"))
    return {"metric": "macro_auroc", "value": val, "ci_low": lo, "ci_high": hi,
            "acc": acc, "f1": f1, "best_params": gs.best_params_,
            "n_test": int(len(yt)), "n_classes": int(len(classes)),
            "metrics": {"macro_auroc": val, "acc": acc, "macro_f1": f1}}


def papagei_eval(X_train, y_train, X_test, y_test, *, regression: bool, cv: int = 4, seed=None) -> Dict:
    if regression:
        return papagei_regression(X_train, y_train, X_test, y_test, cv=cv, seed=seed)
    n_classes = len(np.unique(np.asarray(y_test).ravel()))
    if n_classes > 2:
        return papagei_multiclass(X_train, y_train, X_test, y_test, cv=cv, seed=seed)
    return papagei_classification(X_train, y_train, X_test, y_test, cv=cv, seed=seed)


def papagei_regression(X_train, y_train, X_test, y_test, *, cv: int = 4, seed=None) -> Dict:
    _silence_sklearn()
    from sklearn.linear_model import Ridge
    from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
    from sklearn.model_selection import GridSearchCV
    from sklearn.preprocessing import StandardScaler

    scaler = StandardScaler().fit(X_train)
    X_train, X_test = scaler.transform(X_train), scaler.transform(X_test)
    param_grid = {"alpha": [0.1, 1.0, 10.0, 100.0], "solver": ["auto", "cholesky", "sparse_cg"]}
    gs = GridSearchCV(Ridge(), param_grid, cv=_cv_arg(cv, seed, stratified=False), scoring="neg_mean_squared_error",
                      n_jobs=1, error_score=np.nan)
    gs.fit(X_train, np.asarray(y_train).ravel())
    pred = gs.predict(X_test)
    yt = np.asarray(y_test).ravel()
    mae_lo, mae_hi = _bootstrap_ci(yt, pred, mean_absolute_error)
    mae = float(mean_absolute_error(yt, pred))
    mse = float(mean_squared_error(yt, pred))
    nz = np.abs(yt) > 1e-8
    mape = float(np.mean(np.abs((yt[nz] - pred[nz]) / yt[nz])) * 100.0) if nz.any() else float("nan")
    r2 = float(r2_score(yt, pred))
    return {
        "metric": "mae", "value": mae, "ci_low": mae_lo, "ci_high": mae_hi,
        "mse": mse, "mape": mape, "r2": r2, "best_params": gs.best_params_,
        "n_test": int(len(yt)),
        "metrics": {"mae": mae, "mse": mse, "mape": mape, "r2": r2},
    }
