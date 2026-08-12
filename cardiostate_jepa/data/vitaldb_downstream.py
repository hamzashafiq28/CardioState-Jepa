
from __future__ import annotations

from pathlib import Path

import numpy as np
from scipy.signal import resample_poly

from .ppg_affect import PPGWindowDataset
from .vitaldb_shards import _bucket, _split_range

_ROOT = "./data/vitaldb_windows"
_NATIVE_FS = 500
_FS_TGT = 125
_WIN = 1250
_CAPS = {"train": 6000, "val": 3000, "test": 3000}


def _hr_from_ecg(ecg: np.ndarray, fs: int) -> float | None:
    try:
        from ..physics.anchors import detect_ecg_rpeaks
        r = np.asarray(detect_ecg_rpeaks(ecg, int(fs)), dtype=np.float64)
    except Exception:
        return None
    if r.size < 3:
        return None
    rr = np.diff(r) / fs
    rr = rr[(rr > 0.3) & (rr < 2.0)]
    if rr.size < 2:
        return None
    hr = 60.0 / float(np.median(rr))
    return hr if 30.0 <= hr <= 200.0 else None


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return ((x - x.mean()) / (sd + 1e-8)).astype(np.float32) if sd > 1e-8 else x.astype(np.float32)


def _fit(x: np.ndarray, n: int) -> np.ndarray:
    return x[:n] if len(x) >= n else np.pad(x, (0, n - len(x)))


def _read_split(root: str, split: str, rng: np.random.RandomState):
    import pandas as pd

    root = Path(root)
    meta_path = root / "metadata.csv"
    if not meta_path.exists():
        raise FileNotFoundError(
            f"VitalDB shard manifest missing: {meta_path}. Run "
            f"`python -m cardiostate_jepa.scripts.prepare_vitaldb --out {root}` first."
        )
    meta = pd.read_csv(meta_path)
    lo, hi = _split_range(split, 0.2, 0.2)
    meta = meta[meta["subject_id"].map(lambda s: lo <= _bucket(s) < hi)].reset_index(drop=True)
    cap = _CAPS.get(split)
    if cap and len(meta) > cap:
        sel = rng.choice(len(meta), size=cap, replace=False)
        meta = meta.iloc[sorted(sel)].reset_index(drop=True)

    cache: dict = {}
    X, y, subj = [], [], []
    for _, row in meta.iterrows():
        name = row["shard"]
        arr = cache.get(name)
        if arr is None:
            arr = np.load(root / name, mmap_mode="r")
            cache[name] = arr
        win = np.asarray(arr[int(row["row"])], dtype=np.float32)
        ecg_raw, ppg_raw = win[0], win[1]
        hr = _hr_from_ecg(ecg_raw, _NATIVE_FS)
        if hr is None:
            continue
        ppg = resample_poly(ppg_raw.astype(np.float64).ravel(), _FS_TGT, _NATIVE_FS).astype(np.float32)
        X.append(_zscore(_fit(ppg, _WIN))[None, :])
        y.append(hr)
        subj.append(f"vitaldb_{row['subject_id']}")
    if not X:
        raise RuntimeError(f"no usable VitalDB PPG windows for split={split!r}")
    return np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(subj)


def build_vitaldb(task: str = "hr"):
    if task != "hr":
        raise ValueError(f"vitaldb downstream supports task 'hr', got {task!r}")
    rng = np.random.RandomState(0)
    splits = {sp: _read_split(_ROOT, sp, rng) for sp in ("train", "val", "test")}
    return (
        PPGWindowDataset(*splits["train"]),
        PPGWindowDataset(*splits["val"]),
        PPGWindowDataset(*splits["test"]),
        None,
    )
