
import hashlib
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


PPG_BP_TASKS = ("htn", "sbp", "dbp", "hr")

_MANIFEST_RELS = (
    "PPG_BP_dataset-master/Data File/PPG-BP dataset.xlsx",
    "Data File/PPG-BP dataset.xlsx",
    "PPG-BP dataset.xlsx",
)
_SIGNAL_DIR_RELS = (
    "PPG_BP_dataset-master/Data File/0_subject",
    "Data File/0_subject",
    "0_subject",
)


def _patient_bucket(subject_id, buckets: int = 100) -> int:
    return int(hashlib.sha1(str(subject_id).encode("utf-8")).hexdigest(), 16) % buckets


def _find_first_existing(root: Path, candidates) -> Path:
    for rel in candidates:
        cand = root / rel
        if cand.exists():
            return cand
    raise FileNotFoundError(
        f"None of these paths exist under {root}: {list(candidates)}"
    )


def _load_manifest(ppg_root: Path) -> pd.DataFrame:
    xlsx = _find_first_existing(Path(ppg_root), _MANIFEST_RELS)
    df = pd.read_excel(xlsx, header=1)
    df.columns = [str(c).strip() for c in df.columns]
    rename = {
        "subject_ID": "subject_id",
        "Sex(M/F)": "sex",
        "Age(year)": "age",
        "Height(cm)": "height",
        "Weight(kg)": "weight",
        "Systolic Blood Pressure(mmHg)": "sbp",
        "Diastolic Blood Pressure(mmHg)": "dbp",
        "Heart Rate(b/m)": "hr",
        "BMI(kg/m^2)": "bmi",
        "Hypertension": "htn_label_raw",
    }
    df = df.rename(columns=rename)
    df = df.dropna(subset=["subject_id", "sbp", "dbp"]).reset_index(drop=True)
    df["subject_id"] = df["subject_id"].astype(int)
    df["sbp"] = df["sbp"].astype(float)
    df["dbp"] = df["dbp"].astype(float)
    return df


def _expand_to_records(manifest_df: pd.DataFrame, ppg_root: Path) -> pd.DataFrame:
    sigs_dir = _find_first_existing(Path(ppg_root), _SIGNAL_DIR_RELS)
    rows = []
    for _, row in manifest_df.iterrows():
        sid = int(row["subject_id"])
        for rec_num in range(1, 6):
            fpath = sigs_dir / f"{sid}_{rec_num}.txt"
            if not fpath.exists():
                continue
            rows.append({
                "subject_id": sid,
                "rec_num": rec_num,
                "filepath": str(fpath),
                "sbp": float(row["sbp"]),
                "dbp": float(row["dbp"]),
                "hr": float(row.get("hr", np.nan)) if pd.notna(row.get("hr", np.nan)) else np.nan,
                "age": float(row.get("age", np.nan)) if pd.notna(row.get("age", np.nan)) else np.nan,
                "sex": str(row.get("sex", "U")),
            })
    return pd.DataFrame(rows)


def build_ppg_bp_records(
    ppg_root,
    task: str = "htn",
    sbp_threshold: float = 140.0,
    dbp_threshold: float = 90.0,
) -> tuple[pd.DataFrame, Optional[list[str]]]:
    task = task.lower()
    assert task in PPG_BP_TASKS, f"Unknown task {task!r}; choose {PPG_BP_TASKS}"
    manifest = _load_manifest(Path(ppg_root))
    records = _expand_to_records(manifest, Path(ppg_root))
    if records.empty:
        raise RuntimeError(f"No PPG records found under {ppg_root!r}")

    if task == "htn":
        records["label"] = (
            (records["sbp"] >= sbp_threshold) | (records["dbp"] >= dbp_threshold)
        ).astype(int)
        return records, ["hypertension"]
    if task == "sbp":
        records["label"] = records["sbp"].astype(float)
        return records, None
    if task == "dbp":
        records["label"] = records["dbp"].astype(float)
        return records, None
    records = records.dropna(subset=["hr"]).reset_index(drop=True)
    records["label"] = records["hr"].astype(float)
    return records, None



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


def _quantile_stratified_subsample(
    df: pd.DataFrame,
    fraction: float,
    seed: int,
    n_buckets: int = 10,
    target_col: str = "label",
) -> pd.DataFrame:
    if fraction >= 1.0:
        return df.reset_index(drop=True)
    rng = np.random.RandomState(seed)
    values = df[target_col].values.astype(np.float64)
    edges = np.quantile(values, np.linspace(0.0, 1.0, n_buckets + 1))
    edges[0] -= 1e-6
    edges[-1] += 1e-6
    bucket = np.clip(np.digitize(values, edges) - 1, 0, n_buckets - 1)
    chosen = []
    for b in range(n_buckets):
        idx = np.where(bucket == b)[0]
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
    df["_bucket"] = df["subject_id"].map(lambda s: _patient_bucket(s, buckets))
    n_train_b = int(round(train_ratio * buckets))
    n_val_b = int(round(val_ratio * buckets))
    train = df[df["_bucket"] < n_train_b].drop(columns=["_bucket"]).reset_index(drop=True)
    val = df[
        (df["_bucket"] >= n_train_b) & (df["_bucket"] < n_train_b + n_val_b)
    ].drop(columns=["_bucket"]).reset_index(drop=True)
    test = df[df["_bucket"] >= n_train_b + n_val_b].drop(columns=["_bucket"]).reset_index(drop=True)
    return train, val, test


def make_ppg_bp_splits(
    ppg_root,
    task: str = "htn",
    fs_source: int = 210,
    fs_target: Optional[int] = 125,
    target_length: Optional[int] = None,
    train_fraction: float = 1.0,
    seed: int = 0,
    train_ratio: float = 0.60,
    val_ratio: float = 0.20,
    buckets: int = 100,
    stratified_subsample: bool = True,
    normalize: bool = True,
    sbp_threshold: float = 140.0,
    dbp_threshold: float = 90.0,
    cache_in_memory: bool = True,
) -> tuple["PPGBPDataset", "PPGBPDataset", "PPGBPDataset", Optional[list[str]]]:
    df, classes = build_ppg_bp_records(
        ppg_root, task=task,
        sbp_threshold=sbp_threshold, dbp_threshold=dbp_threshold,
    )
    train, val, test = _patient_disjoint_split(
        df, train_ratio=train_ratio, val_ratio=val_ratio, buckets=buckets,
    )

    if train_fraction < 1.0:
        if stratified_subsample:
            train = (
                _binary_stratified_subsample(train, train_fraction, seed)
                if task == "htn"
                else _quantile_stratified_subsample(train, train_fraction, seed)
            )
        else:
            n = max(1, int(round(train_fraction * len(train))))
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(train), size=n, replace=False)
            train = train.iloc[idx].reset_index(drop=True)

    fs_eff = fs_target if fs_target else fs_source
    if target_length is None:
        target_length = int(round(2100 * fs_eff / fs_source))
    kw = dict(
        target_length=target_length, normalize=normalize,
        cache_in_memory=cache_in_memory,
        fs_source=fs_source, fs_target=fs_target,
    )
    return (
        PPGBPDataset(train, **kw),
        PPGBPDataset(val, **kw),
        PPGBPDataset(test, **kw),
        classes,
    )



class PPGBPDataset(Dataset):

    def __init__(
        self,
        df: pd.DataFrame,
        target_length: int = 1250,
        normalize: bool = True,
        cache_in_memory: bool = True,
        fs_source: int = 210,
        fs_target: Optional[int] = 125,
    ):
        self.df = df.reset_index(drop=True)
        self.target_length = target_length
        self.normalize = normalize
        self.fs_source = fs_source
        self.fs_target = fs_target
        self._cache: Optional[np.ndarray] = None
        if cache_in_memory and len(self.df) > 0:
            self._cache = np.zeros((len(self.df), 1, target_length), dtype=np.float32)
            for i in range(len(self.df)):
                self._cache[i] = self._read(i)

    def __len__(self) -> int:
        return len(self.df)

    def _read(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        sig = np.loadtxt(row["filepath"], dtype=np.float32).reshape(1, -1)
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        if self.fs_target and self.fs_target != self.fs_source:
            from scipy.signal import resample_poly
            from math import gcd
            g = gcd(self.fs_target, self.fs_source)
            up = self.fs_target // g
            down = self.fs_source // g
            sig = resample_poly(sig, up, down, axis=-1).astype(np.float32, copy=False)
        T = sig.shape[-1]
        if T < self.target_length:
            pad = np.zeros((1, self.target_length - T), dtype=np.float32)
            sig = np.concatenate([sig, pad], axis=-1)
        elif T > self.target_length:
            sig = sig[:, : self.target_length]
        return sig

    def __getitem__(self, idx: int) -> dict:
        sig = (
            self._cache[idx] if self._cache is not None else self._read(idx)
        )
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
            "ecg_id": int(row["subject_id"]),
        }
