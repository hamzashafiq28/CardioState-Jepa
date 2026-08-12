
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd

from .pcg_circor import PCGDataset, _binary_stratified_subsample

_DEFAULT_ZIP = (
    "./data/PCG/"
    "classification-of-heart-sound-recordings-the-physionetcomputing-in-cardiology-challenge-2016-1.0.0.zip"
)
_INNER_ROOT = (
    "classification-of-heart-sound-recordings-the-physionet-computing-in-cardiology-challenge-2016-1.0.0"
)
_CINC_FS = 2000
_DBS = ("a", "b", "c", "d", "e", "f")

CINC_TASKS = ("abnormal",)


def _rec_int(rec: str) -> int:
    return int(hashlib.sha1(rec.encode("utf-8")).hexdigest(), 16)


def build_cinc2016_records(zip_path: str | Path = _DEFAULT_ZIP) -> tuple[pd.DataFrame, list[str]]:
    """One row per recording: wav member, binary label (1=abnormal, 0=normal),
    source database, and a stable per-record integer id."""
    zp = Path(zip_path)
    if not zp.exists():
        raise FileNotFoundError(f"PhysioNet/CinC 2016 zip not found: {zp}")
    rows = []
    with zipfile.ZipFile(zp) as zf:
        wav_by_name = {n.rsplit("/", 1)[-1]: n for n in zf.namelist() if n.endswith(".wav")}
        for db in _DBS:
            try:
                txt = zf.read(f"{_INNER_ROOT}/training-{db}/REFERENCE.csv").decode()
            except KeyError:
                continue
            for line in txt.splitlines():
                line = line.strip()
                if not line:
                    continue
                parts = line.split(",")
                rec = parts[0].strip()
                wav = wav_by_name.get(f"{rec}.wav")
                if wav is None:
                    continue
                rows.append({
                    "record": rec,
                    "wav": wav,
                    "database": db,
                    "label": 1 if parts[1].strip() == "1" else 0,
                    "patient_id": _rec_int(rec) % (10 ** 9),
                })
    return pd.DataFrame(rows), ["abnormal"]


def _record_disjoint_split(
    df: pd.DataFrame, train_ratio: float = 0.60, val_ratio: float = 0.20, buckets: int = 100
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    df = df.copy()
    df["_bucket"] = df["record"].map(lambda r: _rec_int(str(r)) % buckets)
    n_tr = int(round(train_ratio * buckets))
    n_va = int(round(val_ratio * buckets))
    tr = df[df["_bucket"] < n_tr].drop(columns=["_bucket"]).reset_index(drop=True)
    va = df[(df["_bucket"] >= n_tr) & (df["_bucket"] < n_tr + n_va)].drop(columns=["_bucket"]).reset_index(drop=True)
    te = df[df["_bucket"] >= n_tr + n_va].drop(columns=["_bucket"]).reset_index(drop=True)
    return tr, va, te


def _database_disjoint_split(
    df: pd.DataFrame, test_dbs: tuple = ("d", "f"), val_dbs: tuple = ("c",)
) -> tuple[pd.DataFrame, pd.DataFrame, pd.DataFrame]:
    """Hold out whole databases (recording devices) for val/test so no device is
    shared with train -> removes the acquisition/device shortcut. Default trains on
    {a,b,e}, val {c}, test {d,f}; every database has both classes."""
    test_dbs, val_dbs = set(test_dbs), set(val_dbs)
    te = df[df["database"].isin(test_dbs)].reset_index(drop=True)
    va = df[df["database"].isin(val_dbs)].reset_index(drop=True)
    tr = df[~df["database"].isin(test_dbs | val_dbs)].reset_index(drop=True)
    return tr, va, te


def make_cinc2016_splits(
    zip_path: str | Path = _DEFAULT_ZIP,
    task: str = "abnormal",
    fs_source: int = _CINC_FS,
    fs_target: Optional[int] = 4000,
    target_seconds: float = 5.0,
    train_fraction: float = 1.0,
    seed: int = 0,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    buckets: int = 100,
    stratified_subsample: bool = False,
    normalize: bool = True,
    cache_in_memory: bool = True,
    full_length: bool = True,
    split_mode: str = "record",
    test_dbs: tuple = ("d", "f"),
    val_dbs: tuple = ("c",),
    **_ignored,
) -> tuple["PCGDataset", "PCGDataset", "PCGDataset", list[str]]:
    assert task.lower() in CINC_TASKS, f"Unknown task {task!r}; choose {CINC_TASKS}"
    df, classes = build_cinc2016_records(zip_path)
    if split_mode == "database":
        tr, va, te = _database_disjoint_split(df, test_dbs=test_dbs, val_dbs=val_dbs)
    else:
        tr, va, te = _record_disjoint_split(df, train_ratio=train_ratio, val_ratio=val_ratio, buckets=buckets)
    if train_fraction < 1.0:
        if stratified_subsample:
            tr = _binary_stratified_subsample(tr, train_fraction, seed)
        else:
            n = max(1, int(round(train_fraction * len(tr))))
            rng = np.random.RandomState(seed)
            tr = tr.iloc[rng.choice(len(tr), size=n, replace=False)].reset_index(drop=True)

    # full_length=True feeds the whole recording (any-length stem); the probe must
    # then run at batch_size=1 (variable lengths can't be stacked). Otherwise crop
    # to a fixed 5 s window (the pretraining length) and cache in memory.
    fs_eff = fs_target if fs_target else fs_source
    target_length = None if full_length else int(round(target_seconds * fs_eff))
    kw = dict(
        zip_path=str(zip_path), target_length=target_length, normalize=normalize,
        cache_in_memory=(cache_in_memory and not full_length),
        fs_source=fs_source, fs_target=fs_target,
    )
    return PCGDataset(tr, **kw), PCGDataset(va, **kw), PCGDataset(te, **kw), classes
