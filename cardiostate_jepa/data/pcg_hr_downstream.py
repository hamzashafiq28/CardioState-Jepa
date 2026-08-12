
from __future__ import annotations

import numpy as np

from .ppg_affect import PPGWindowDataset

P = "./data"
_EPH_ROOT = f"{P}/ephnogram_extracted"
_SENS_ZIP = (f"{P}/senssmarttech-database-of-cardiovascular-signals-synchronously-recorded-by-an-"
             f"electrocardiograph-phonocardiograph-photoplethysmograph-and-accelerometer-1.0.0.zip")
_ECG_FS = 500
_PCG_FS = 4000
_PCG_LEN = 20000
_WPR = 24


def _hr_from_ecg(ecg_multi: np.ndarray, fs: int) -> float | None:
    try:
        from ..physics.anchors import detect_ecg_rpeaks
        ecg = np.asarray(ecg_multi, dtype=np.float64)
        if ecg.ndim == 2:
            ecg = ecg[int(np.argmax(ecg.std(axis=1)))]
        r = np.asarray(detect_ecg_rpeaks(ecg.ravel(), int(fs)), dtype=np.float64)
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
    x = x.reshape(1, -1)
    t = x.shape[-1]
    if t == n:
        return x
    return x[:, :n] if t > n else np.pad(x, ((0, 0), (0, n - t)))


def _harvest(ds, prefix: str, X: list, y: list, subj: list) -> None:
    for i in range(len(ds)):
        item = ds[i]
        if "pcg" not in item or "ecg" not in item:
            continue
        hr = _hr_from_ecg(np.asarray(item["ecg"]), _ECG_FS)
        if hr is None:
            continue
        pcg = _fit(np.asarray(item["pcg"], dtype=np.float32), _PCG_LEN)
        X.append(_zscore(pcg))
        y.append(hr)
        subj.append(f"{prefix}_{item.get('subject_id', i)}")


def _build_ephnogram(split: str, X, y, subj) -> None:
    try:
        from .paired_ephnogram import EphnogramPairedDataset
        ds = EphnogramPairedDataset(
            extracted_root=_EPH_ROOT, split=split,
            ecg_fs_target=_ECG_FS, pcg_fs_target=_PCG_FS,
            windows_per_record=_WPR, eval_windows_per_record=_WPR)
        _harvest(ds, "ephnogram", X, y, subj)
    except Exception as e:
        print(f"[pcg_hr] EPHNOGRAM/{split} skipped: {e}")


def _build_senssmart(split: str, X, y, subj) -> None:
    try:
        from .senssmart import SensSmartTriModalDataset
        ds = SensSmartTriModalDataset(
            zip_path=_SENS_ZIP, split=split,
            ecg_fs_target=_ECG_FS, ppg_fs_target=200, pcg_fs_target=_PCG_FS,
            native_fs=1000, pcg_seconds=5.0, windows_per_record=_WPR,
            ecg_lead="II", ppg_channel="carotid_880nm")
        _harvest(ds, "senssmart", X, y, subj)
    except Exception as e:
        print(f"[pcg_hr] SensSmart/{split} skipped: {e}")


def _read_split(split: str, sources):
    X, y, subj = [], [], []
    if "ephnogram" in sources:
        _build_ephnogram(split, X, y, subj)
    if "senssmart" in sources:
        _build_senssmart(split, X, y, subj)
    if not X:
        raise RuntimeError(f"no usable PCG-HR windows for split={split!r} (sources={sources})")
    return np.asarray(X, np.float32), np.asarray(y, np.float32), np.asarray(subj)


def build_pcg_hr(task: str = "hr", sources=("ephnogram", "senssmart")):
    if task != "hr":
        raise ValueError(f"pcg_hr downstream supports task 'hr', got {task!r}")
    splits = {sp: _read_split(sp, sources) for sp in ("train", "val", "test")}
    return (
        PPGWindowDataset(*splits["train"]),
        PPGWindowDataset(*splits["val"]),
        PPGWindowDataset(*splits["test"]),
        None,
    )
