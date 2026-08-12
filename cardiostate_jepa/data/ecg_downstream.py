"""
ECG downstream dataset loaders — PTB-XL, CSN (Chapman), CPSC (ICBEB).

Paths mirror exactly what OpenECG/eval_signal.py uses so that our baselines
are evaluated identically to the published OpenECG results.

All datasets return items with keys:
    ecg   : (12, 5000) float32 tensor  (500 Hz, 10 s)
    label : (C,) float32 tensor        (multi-hot)
    ecg_id: str
"""

from __future__ import annotations

import os
from pathlib import Path
from typing import List, Tuple

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

# ── root that can be overridden via env var ────────────────────────────────────
_DBETA = Path(os.environ.get(
    "ECG_DOWNSTREAM_ROOT",
    "./data/ecg_downstream",
))

_TARGET_LEN = 5000   # 500 Hz × 10 s


def _pad_or_crop(ecg: np.ndarray, length: int = _TARGET_LEN) -> np.ndarray:
    T = ecg.shape[1]
    if T < length:
        return np.pad(ecg, ((0, 0), (0, length - T)), mode="constant")
    return ecg[:, :length]


def _swap_leads(ecg: np.ndarray) -> np.ndarray:
    """Swap leads 4 & 5 — same pre-processing as OpenECG eval_signal.py."""
    if ecg.shape[0] >= 6:
        ecg = ecg.copy()
        ecg[[4, 5]] = ecg[[5, 4]]
    return ecg


# ── Generic Dataset wrapper ────────────────────────────────────────────────────

class _ECGDataset(Dataset):
    def __init__(self, ecgs: np.ndarray, labels: np.ndarray, ids: List[str]):
        self.ecgs   = ecgs      # (N, 12, 5000) float32
        self.labels = labels    # (N, C) float32
        self.ids    = ids

    def __len__(self) -> int:
        return len(self.ecgs)

    def __getitem__(self, idx: int) -> dict:
        return {
            "ecg":    torch.tensor(self.ecgs[idx],   dtype=torch.float32),
            "label":  torch.tensor(self.labels[idx], dtype=torch.float32),
            "ecg_id": self.ids[idx],
        }


# ── PTB-XL ────────────────────────────────────────────────────────────────────
# task ∈ {super_class, sub_class, form, rhythm}
# Our submit_all.sh uses shorthand: super→super_class, sub→sub_class

_PTBXL_TASK_MAP = {
    "super":       "super_class",
    "super_class": "super_class",
    "sub":         "sub_class",
    "sub_class":   "sub_class",
    "form":        "form",
    "rhythm":      "rhythm",
}

_PTBXL_RECORDS = _DBETA / "ptbxl" / "ptb-xl-a-large-publicly-available-electrocardiography-dataset-1.0.3"

# Decoding WFDB/mat records is the slow part of these evals (single-threaded, GPU
# idle). The signals are identical across every checkpoint eval, so cache the
# decoded (X, y, ids) per dataset/task/split and decode in parallel on first build.
_ECG_CACHE = Path(os.environ.get("ECG_DOWNSTREAM_CACHE",
                                 "runs/cardiostate_jepa/cache/ecg_downstream"))
_ECG_DECODE_WORKERS = int(os.environ.get("ECG_DECODE_WORKERS", "16"))


def _cached_split(key: str, fn):
    """Return (X, y, ids), reading a .npz disk cache when present else building + caching."""
    p = _ECG_CACHE / f"{key}.npz"
    if p.exists():
        try:
            d = np.load(p, allow_pickle=True)
            return d["X"], d["y"], [str(s) for s in d["ids"]]
        except Exception as e:  # corrupt/partial cache -> rebuild
            print(f"[ecg-cache] ignoring unreadable {p}: {e}", flush=True)
    X, y, ids = fn()
    try:
        _ECG_CACHE.mkdir(parents=True, exist_ok=True)
        tmp = p.with_name(p.name + f".tmp{os.getpid()}.npz")   # end in .npz so savez won't re-append
        np.savez(str(tmp), X=X, y=y, ids=np.array(ids, dtype=object))
        os.replace(tmp, p)                                     # atomic publish
        print(f"[ecg-cache] wrote {p} ({X.shape})", flush=True)
    except Exception as e:
        print(f"[ecg-cache] warn: could not write {p}: {e}", flush=True)
    return X, y, ids


def _decode_parallel(items, fn):
    """Thread-map fn over items (WFDB/mat reads are I/O-bound) preserving order."""
    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(max_workers=max(1, _ECG_DECODE_WORKERS)) as ex:
        return list(ex.map(fn, items))


def _load_ptbxl_split(label_type: str, split: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    def _compute():
        import wfdb
        csv_path = _DBETA / "ptbxl" / label_type / f"ptbxl_{label_type}_{split}.csv"
        df = pd.read_csv(csv_path)
        idx0 = df.columns.get_loc(label_type)
        label_cols = df.columns[idx0 + 1:]
        fns = df["filename_hr"].astype(str).tolist()

        def _one(fn):
            ecg = wfdb.rdrecord(str(_PTBXL_RECORDS / fn)).p_signal.T.astype(np.float32)
            ecg = _pad_or_crop(_swap_leads(ecg))
            return (ecg - ecg.min()) / (ecg.max() - ecg.min() + 1e-8)

        ecgs = _decode_parallel(fns, _one)
        labels = df[label_cols].values.astype(np.float32)
        return np.stack(ecgs), labels, fns

    return _cached_split(f"ptbxl_{label_type}_{split}", _compute)


def make_ptbxl_datasets(task: str) -> Tuple[_ECGDataset, _ECGDataset, _ECGDataset, List[str]]:
    label_type = _PTBXL_TASK_MAP.get(task)
    if label_type is None:
        raise ValueError(f"Unknown PTB-XL task {task!r}. Choose from {list(_PTBXL_TASK_MAP)}")

    csv_any = pd.read_csv(_DBETA / "ptbxl" / label_type / f"ptbxl_{label_type}_train.csv")
    idx0 = csv_any.columns.get_loc(label_type)
    classes = list(csv_any.columns[idx0 + 1:])

    print(f"[ptbxl/{task}] loading train ...")
    tr = _load_ptbxl_split(label_type, "train")
    print(f"[ptbxl/{task}] loading val ...")
    va = _load_ptbxl_split(label_type, "val")
    print(f"[ptbxl/{task}] loading test ...")
    te = _load_ptbxl_split(label_type, "test")

    return (_ECGDataset(*tr), _ECGDataset(*va), _ECGDataset(*te), classes)


# ── CSN / Chapman ─────────────────────────────────────────────────────────────
# ecg_path in CSV: "/chapman/WFDBRecords/xx/xxx/JSxxxxx.mat"  (leading /)
# root for loadmat: _DBETA  →  _DBETA / "chapman" / "WFDBRecords" / ...

_CSN_ROOT = _DBETA  # join with ecg_path[1:]


def _load_csn_split(split: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    def _compute():
        from scipy.io import loadmat
        csv_path = _DBETA / "chapman" / "chapman" / f"chapman_{split}.csv"
        df = pd.read_csv(csv_path)
        idx0 = df.columns.get_loc("diagnose")
        label_cols = df.columns[idx0 + 1:]
        paths = df["ecg_path"].astype(str).tolist()

        def _one(pth):
            ecg = loadmat(str(_CSN_ROOT / pth.lstrip("/")))["val"].astype(np.float32)
            ecg = _pad_or_crop(_swap_leads(ecg))
            return (ecg - ecg.min()) / (ecg.max() - ecg.min() + 1e-8)

        ecgs = _decode_parallel(paths, _one)
        labels = df[label_cols].values.astype(np.float32)
        return np.stack(ecgs), labels, paths

    return _cached_split(f"csn_{split}", _compute)


def make_csn_datasets(task: str = "icd") -> Tuple[_ECGDataset, _ECGDataset, _ECGDataset, List[str]]:
    csv_any = pd.read_csv(_DBETA / "chapman" / "chapman" / "chapman_train.csv")
    idx0 = csv_any.columns.get_loc("diagnose")
    classes = list(csv_any.columns[idx0 + 1:])

    print("[csn] loading train ...")
    tr = _load_csn_split("train")
    print("[csn] loading val ...")
    va = _load_csn_split("val")
    print("[csn] loading test ...")
    te = _load_csn_split("test")

    return (_ECGDataset(*tr), _ECGDataset(*va), _ECGDataset(*te), classes)


# ── CPSC / ICBEB ──────────────────────────────────────────────────────────────
# filename column has no extension; mat files at _DBETA/icbeb/cpsc2018/{filename}.mat

_CPSC_ROOT = _DBETA / "icbeb" / "cpsc2018"


def _load_cpsc_split(split: str) -> Tuple[np.ndarray, np.ndarray, List[str]]:
    def _compute():
        from scipy.io import loadmat
        csv_path = _DBETA / "icbeb" / "icbeb" / f"icbeb_{split}.csv"
        df = pd.read_csv(csv_path)
        idx0 = df.columns.get_loc("scp_codes")
        label_cols = df.columns[idx0 + 1:]
        fns = df["filename"].astype(str).tolist()

        def _one(fn):
            ecg = loadmat(str(_CPSC_ROOT / (fn + ".mat")))["val"].astype(np.float32)
            ecg = _pad_or_crop(_swap_leads(ecg))
            return (ecg - ecg.min()) / (ecg.max() - ecg.min() + 1e-8)

        ecgs = _decode_parallel(fns, _one)
        labels = df[label_cols].values.astype(np.float32)
        return np.stack(ecgs), labels, fns

    return _cached_split(f"cpsc_{split}", _compute)


def make_cpsc_datasets(task: str = "label") -> Tuple[_ECGDataset, _ECGDataset, _ECGDataset, List[str]]:
    csv_any = pd.read_csv(_DBETA / "icbeb" / "icbeb" / "icbeb_train.csv")
    idx0 = csv_any.columns.get_loc("scp_codes")
    classes = list(csv_any.columns[idx0 + 1:])

    print("[cpsc] loading train ...")
    tr = _load_cpsc_split("train")
    print("[cpsc] loading val ...")
    va = _load_cpsc_split("val")
    print("[cpsc] loading test ...")
    te = _load_cpsc_split("test")

    return (_ECGDataset(*tr), _ECGDataset(*va), _ECGDataset(*te), classes)
