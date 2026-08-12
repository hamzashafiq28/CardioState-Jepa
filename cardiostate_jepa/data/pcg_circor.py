
from __future__ import annotations

import hashlib
import io
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PCG_TASKS = ("murmur", "outcome")

_DEFAULT_ZIP = (
    "./data/PCG/"
    "the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip"
)
_INNER_ROOT = "the-circor-digiscope-phonocardiogram-dataset-1.0.3"
_CIRCOR_FS = 4000
_LOC_CODES = ("AV", "PV", "TV", "MV", "Phc")


def _patient_bucket(pid, buckets: int = 100) -> int:
    return int(hashlib.sha1(str(pid).encode("utf-8")).hexdigest(), 16) % buckets



def _load_training_csv(zf: zipfile.ZipFile) -> pd.DataFrame:
    name = f"{_INNER_ROOT}/training_data.csv"
    with zf.open(name) as f:
        df = pd.read_csv(f)
    df.columns = [str(c).strip().rstrip(":") for c in df.columns]
    rename = {
        "Patient ID": "patient_id",
        "Recording locations": "locations",
        "Murmur": "murmur_patient",
        "Murmur locations": "murmur_locations",
        "Outcome": "outcome",
    }
    df = df.rename(columns=rename)
    df["patient_id"] = df["patient_id"].astype(int)
    return df


def _split_murmur_locations(val) -> list[str]:
    if isinstance(val, float) and np.isnan(val):
        return []
    s = str(val).strip()
    if not s or s.lower() == "nan":
        return []
    return [tok.strip() for tok in s.split("+") if tok.strip()]


def _list_recordings(zf: zipfile.ZipFile) -> dict[tuple[int, str], str]:
    out: dict[tuple[int, str], list[str]] = {}
    prefix = f"{_INNER_ROOT}/training_data/"
    for name in zf.namelist():
        if not name.startswith(prefix) or not name.endswith(".wav"):
            continue
        stem = Path(name).stem
        parts = stem.split("_")
        if len(parts) < 2 or not parts[0].isdigit():
            continue
        pid = int(parts[0])
        loc = parts[1]
        if loc not in _LOC_CODES:
            continue
        out.setdefault((pid, loc), []).append(name)
    flat: list[tuple[int, str, str]] = []
    for (pid, loc), wavs in out.items():
        for w in wavs:
            flat.append((pid, loc, w))
    return flat


def build_pcg_records(
    zip_path: str | Path = _DEFAULT_ZIP,
    task: str = "murmur",
    drop_unknown: bool = True,
) -> tuple[pd.DataFrame, list[str]]:
    task = task.lower()
    assert task in PCG_TASKS, f"Unknown task {task!r}; choose {PCG_TASKS}"
    zp = Path(zip_path)
    if not zp.exists():
        raise FileNotFoundError(f"CirCor zip not found: {zp}")

    with zipfile.ZipFile(zp) as zf:
        meta = _load_training_csv(zf)
        recordings = _list_recordings(zf)
    rec_df = pd.DataFrame(recordings, columns=["patient_id", "location", "wav"])
    df = rec_df.merge(meta, on="patient_id", how="inner")

    if task == "murmur":
        def _label(row):
            pat = str(row["murmur_patient"]).strip()
            if pat == "Absent":
                return 0
            if pat == "Unknown":
                return -1
            if pat == "Present":
                locs = _split_murmur_locations(row.get("murmur_locations"))
                return 1 if row["location"] in locs else 0
            return -1
        df["label"] = df.apply(_label, axis=1)
        if drop_unknown:
            df = df[df["label"] >= 0].reset_index(drop=True)
        classes = ["murmur_present"]
    else:
        out = df["outcome"].astype(str).str.strip()
        df["label"] = (out == "Abnormal").astype(int)
        df = df[out.isin(["Normal", "Abnormal"])].reset_index(drop=True)
        classes = ["abnormal"]

    return df, classes



def _binary_stratified_subsample(
    df: pd.DataFrame, fraction: float, seed: int
) -> pd.DataFrame:
    if fraction >= 1.0:
        return df.reset_index(drop=True)
    rng = np.random.RandomState(seed)
    chosen = []
    for cls in sorted(df["label"].unique()):
        idx = np.where(df["label"].values == cls)[0]
        if idx.size == 0:
            continue
        n_take = max(1, int(round(fraction * idx.size)))
        take = rng.choice(idx, size=min(n_take, idx.size), replace=False)
        chosen.extend(take.tolist())
    return df.iloc[sorted(chosen)].reset_index(drop=True)



def _patient_disjoint_split(
    df: pd.DataFrame,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    buckets: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["_bucket"] = df["patient_id"].map(lambda p: _patient_bucket(p, buckets))
    n_train_b = int(round(train_ratio * buckets))
    n_val_b = int(round(val_ratio * buckets))
    train = df[df["_bucket"] < n_train_b].drop(columns=["_bucket"]).reset_index(drop=True)
    val = df[
        (df["_bucket"] >= n_train_b) & (df["_bucket"] < n_train_b + n_val_b)
    ].drop(columns=["_bucket"]).reset_index(drop=True)
    test = df[df["_bucket"] >= n_train_b + n_val_b].drop(columns=["_bucket"]).reset_index(drop=True)
    return train, val, test


def make_pcg_splits(
    zip_path: str | Path = _DEFAULT_ZIP,
    task: str = "murmur",
    fs_source: int = _CIRCOR_FS,
    fs_target: Optional[int] = None,
    target_seconds: float = 5.0,
    train_fraction: float = 1.0,
    seed: int = 0,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    buckets: int = 100,
    stratified_subsample: bool = True,
    normalize: bool = True,
    drop_unknown: bool = True,
    cache_in_memory: bool = True,
) -> tuple["PCGDataset", "PCGDataset", "PCGDataset", list[str]]:
    df, classes = build_pcg_records(zip_path, task=task, drop_unknown=drop_unknown)
    train, val, test = _patient_disjoint_split(
        df, train_ratio=train_ratio, val_ratio=val_ratio, buckets=buckets,
    )
    if train_fraction < 1.0:
        if stratified_subsample:
            train = _binary_stratified_subsample(train, train_fraction, seed)
        else:
            n = max(1, int(round(train_fraction * len(train))))
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(train), size=n, replace=False)
            train = train.iloc[idx].reset_index(drop=True)

    fs_eff = fs_target if fs_target else fs_source
    target_length = int(round(target_seconds * fs_eff))
    kw = dict(
        zip_path=str(zip_path),
        target_length=target_length,
        normalize=normalize,
        cache_in_memory=cache_in_memory,
        fs_source=fs_source, fs_target=fs_target,
    )
    return (
        PCGDataset(train, **kw),
        PCGDataset(val, **kw),
        PCGDataset(test, **kw),
        classes,
    )



class PCGDataset(Dataset):

    def __init__(
        self,
        df: pd.DataFrame,
        zip_path: str,
        target_length: Optional[int] = 20000,   # None = keep full recording (variable length)
        normalize: bool = True,
        cache_in_memory: bool = True,
        fs_source: int = _CIRCOR_FS,
        fs_target: Optional[int] = None,
    ):
        self.df = df.reset_index(drop=True)
        self.zip_path = zip_path
        self.target_length = target_length
        self.normalize = normalize
        self.fs_source = fs_source
        self.fs_target = fs_target
        self._zip: Optional[zipfile.ZipFile] = None
        self._cache: Optional[np.ndarray] = None
        if cache_in_memory and target_length is not None and len(self.df) > 0:
            self._cache = np.zeros((len(self.df), 1, target_length), dtype=np.float32)
            with zipfile.ZipFile(zip_path) as zf:
                for i in range(len(self.df)):
                    self._cache[i] = self._read_from(zf, i)

    def __len__(self) -> int:
        return len(self.df)

    def _read_from(self, zf: zipfile.ZipFile, idx: int) -> np.ndarray:
        import soundfile as sf
        row = self.df.iloc[idx]
        with zf.open(row["wav"]) as f:
            raw = f.read()
        sig, sr = sf.read(io.BytesIO(raw), dtype="float32", always_2d=False)
        if sig.ndim > 1:
            sig = sig.mean(axis=-1)
        sig = sig.astype(np.float32, copy=False)
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        if self.fs_target and self.fs_target != self.fs_source:
            from math import gcd
            from scipy.signal import resample_poly
            g = gcd(self.fs_target, self.fs_source)
            up = self.fs_target // g
            down = self.fs_source // g
            sig = resample_poly(sig, up, down).astype(np.float32, copy=False)
        sig = sig.reshape(1, -1)
        if self.target_length is not None:
            T = sig.shape[-1]
            if T < self.target_length:
                pad = np.zeros((1, self.target_length - T), dtype=np.float32)
                sig = np.concatenate([sig, pad], axis=-1)
            elif T > self.target_length:
                sig = sig[:, : self.target_length]
        return sig

    def _read(self, idx: int) -> np.ndarray:
        if self._zip is None:
            self._zip = zipfile.ZipFile(self.zip_path)
        return self._read_from(self._zip, idx)

    def __getitem__(self, idx: int) -> dict:
        sig = self._cache[idx] if self._cache is not None else self._read(idx)
        sig_t = torch.from_numpy(np.ascontiguousarray(sig)).float()
        if self.normalize:
            mu = sig_t.mean()
            sd = sig_t.std() + 1e-8
            sig_t = (sig_t - mu) / sd
        row = self.df.iloc[idx]
        label = torch.tensor(float(row["label"]), dtype=torch.float32)
        return {
            "ecg": sig_t,
            "label": label,
            "idx": idx,
            "ecg_id": int(row["patient_id"]),
        }
