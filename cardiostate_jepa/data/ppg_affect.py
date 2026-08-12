
from __future__ import annotations

import pickle
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

_FS_SRC = 64
_FS_TGT = 125
_WIN_S = 10
_WIN = _WIN_S * _FS_TGT

P = "./data"
_DALIA_ROOT = f"{P}/ppg_dalia_extracted/PPG_FieldStudy"
_WESAD_ROOT = f"{P}/wesad_extracted/WESAD"


def _resample_125(bvp: np.ndarray) -> np.ndarray:
    from scipy.signal import resample_poly

    return resample_poly(bvp.astype(np.float64).ravel(), _FS_TGT, _FS_SRC).astype(np.float32)


def _zscore(x: np.ndarray) -> np.ndarray:
    sd = x.std()
    return ((x - x.mean()) / (sd + 1e-8)).astype(np.float32) if sd > 1e-8 else x.astype(np.float32)


def _window(sig: np.ndarray):
    n = (len(sig) // _WIN) * _WIN
    for s in range(0, n, _WIN):
        yield s, sig[s:s + _WIN]


def _read_dalia(path: Path, task: str):
    d = pickle.load(open(path, "rb"), encoding="latin1")
    bvp = _resample_125(np.asarray(d["signal"]["wrist"]["BVP"]))
    subj = str(d.get("subject", path.parent.name))
    Xs, ys = [], []
    if task == "hr":
        hr = np.asarray(d["label"], dtype=np.float32)
        for i, h in enumerate(hr):
            s = int(round(i * 2 * _FS_TGT))
            if s + _WIN > len(bvp) or not np.isfinite(h):
                continue
            Xs.append(_zscore(bvp[s:s + _WIN])[None]); ys.append(float(h))
    else:
        act = np.asarray(d["activity"], dtype=np.int64).ravel()
        for s, w in _window(bvp):
            t0 = s / _FS_TGT
            seg = act[int(t0 * 4):int((t0 + _WIN_S) * 4)]
            if seg.size:
                Xs.append(_zscore(w)[None]); ys.append(int(np.bincount(seg).argmax()))
    return Xs, ys, [subj] * len(ys)


def _read_wesad(path: Path, task: str):
    d = pickle.load(open(path, "rb"), encoding="latin1")
    bvp = _resample_125(np.asarray(d["signal"]["wrist"]["BVP"]))
    lab = np.asarray(d["label"], dtype=np.int64).ravel()
    fs_lab = len(lab) / (len(bvp) / _FS_TGT)
    subj = str(d.get("subject", path.parent.name))
    keep = {1, 2, 3, 4}
    remap = {1: 0, 2: 1, 3: 2, 4: 3}
    Xs, ys = [], []
    for s, w in _window(bvp):
        t0, t1 = s / _FS_TGT, (s + _WIN) / _FS_TGT
        seg = lab[int(t0 * fs_lab):int(t1 * fs_lab)]
        seg = seg[np.isin(seg, list(keep))]
        if seg.size < 1:
            continue
        maj = int(np.bincount(seg).argmax())
        if maj not in keep:
            continue
        ys.append(1 if maj == 2 else 0) if task == "stress" else ys.append(remap[maj])
        Xs.append(_zscore(w)[None])
    return Xs, ys, [subj] * len(ys)


class PPGWindowDataset(Dataset):
    def __init__(self, X: np.ndarray, y: np.ndarray, subjects: np.ndarray):
        self.X = X.astype(np.float32)
        self.y = y
        self.subjects = subjects

    def __len__(self) -> int:
        return len(self.X)

    def __getitem__(self, idx: int) -> dict:
        return {
            "ecg": torch.from_numpy(self.X[idx]),
            "label": torch.tensor(self.y[idx]),
            "ecg_id": self.subjects[idx],
            "idx": idx,
        }


def _subject_split(subjects: List[str], val_ratio=0.2, test_ratio=0.2):
    uniq = sorted(set(subjects))
    n = len(uniq)
    n_te = max(1, int(round(test_ratio * n)))
    n_va = max(1, int(round(val_ratio * n)))
    te = set(uniq[n - n_te:])
    va = set(uniq[n - n_te - n_va:n - n_te])
    tr = set(uniq[:n - n_te - n_va])
    return tr, va, te


def _build(root: str, reader, task: str, is_reg: bool):
    files = sorted(Path(root).glob("S*/S*.pkl"))
    if not files:
        raise FileNotFoundError(f"no subject pickles under {root}")
    X, y, subj = [], [], []
    for f in files:
        try:
            xs, ys, ss = reader(f, task)
        except Exception:
            continue
        X += xs; y += ys; subj += ss
    X = np.stack(X, 0) if X else np.zeros((0, 1, _WIN), np.float32)
    y = np.asarray(y, dtype=np.float32 if is_reg else np.int64)
    subj = np.asarray(subj)
    tr, va, te = _subject_split(list(subj))
    def _sel(keep):
        m = np.array([s in keep for s in subj])
        return PPGWindowDataset(X[m], y[m], subj[m])
    classes = [] if is_reg else [str(c) for c in sorted(set(y.tolist()))]
    return _sel(tr), _sel(va), _sel(te), classes


def build_dalia(task: str):
    return _build(_DALIA_ROOT, _read_dalia, task, is_reg=(task == "hr"))


def build_wesad(task: str):
    return _build(_WESAD_ROOT, _read_wesad, task, is_reg=False)
