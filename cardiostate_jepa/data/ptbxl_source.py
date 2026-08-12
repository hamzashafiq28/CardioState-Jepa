
import ast
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
import wfdb
from torch.utils.data import Dataset


SUPERDIAG_CLASSES = ("NORM", "MI", "STTC", "HYP", "CD")

PTBXL_TASKS = ("super", "sub", "form", "rhythm")


def _normalize_per_lead(x: torch.Tensor, clamp: float = 10.0) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True) + 1e-8
    return ((x - mean) / std).clamp(-clamp, clamp)


def build_superdiagnostic_labels(
    ptbxl_root: Path,
) -> tuple[pd.DataFrame, list[str]]:
    ptbxl_root = Path(ptbxl_root)
    df = pd.read_csv(ptbxl_root / "ptbxl_database.csv")
    scp = pd.read_csv(ptbxl_root / "scp_statements.csv", index_col=0)

    diag_to_super = scp[scp["diagnostic"] == 1]["diagnostic_class"].dropna().to_dict()
    classes = list(SUPERDIAG_CLASSES)
    class_to_idx = {c: i for i, c in enumerate(classes)}

    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    def _to_labels(codes_dict):
        label = [0] * len(classes)
        for code in codes_dict:
            if code in diag_to_super:
                cls = diag_to_super[code]
                if cls in class_to_idx:
                    label[class_to_idx[cls]] = 1
        return label

    df["label"] = df["scp_codes"].apply(_to_labels)
    has_any = df["label"].apply(lambda v: any(v))
    df = df[has_any].reset_index(drop=True)
    return df[["ecg_id", "patient_id", "strat_fold", "filename_hr", "label"]], classes


class PTBXLDataset(Dataset):

    LEAD_ORDER = ("I", "II", "III", "AVR", "AVL", "AVF", "V1", "V2", "V3", "V4", "V5", "V6")

    def __init__(
        self,
        ptbxl_root: Path,
        df: pd.DataFrame,
        target_length: int = 5000,
        normalize: bool = True,
        cache_in_memory: bool = False,
        n_leads: int = 12,
        normalization: str = "per_sample_zscore",
        normalization_preset: Optional[str] = None,
        clamp: float = 10.0,
        augmentations=None,
    ):
        self.ptbxl_root = Path(ptbxl_root)
        self.df = df.reset_index(drop=True)
        self.target_length = target_length
        self.normalize = normalize
        self.n_leads = n_leads
        self.cache_in_memory = cache_in_memory
        self.augmentations = augmentations
        self._cache: Optional[np.ndarray] = None

        assert normalization in {"per_sample_zscore", "channel_stats"}, normalization
        self.normalization = normalization
        self.clamp = clamp
        self._stat_mean: Optional[torch.Tensor] = None
        self._stat_std: Optional[torch.Tensor] = None
        if normalization == "channel_stats":
            if not normalization_preset:
                raise ValueError("normalization='channel_stats' requires normalization_preset")
            from ..normalization import get_stats
            stats = get_stats(normalization_preset)
            m, s = stats.as_numpy()
            self._stat_mean = torch.from_numpy(m)
            self._stat_std = torch.from_numpy(s)

        if cache_in_memory:
            self._cache = np.zeros((len(self.df), self.n_leads, target_length), dtype=np.float32)
            for i in range(len(self.df)):
                self._cache[i] = self._read_record(i)

    def __len__(self) -> int:
        return len(self.df)

    def _read_record(self, idx: int) -> np.ndarray:
        row = self.df.iloc[idx]
        rel = str(row["filename_hr"])
        rec = wfdb.rdrecord(str(self.ptbxl_root / rel))
        sig = np.asarray(rec.p_signal, dtype=np.float32)
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        sig = sig.T
        if sig.shape[0] < self.n_leads:
            pad = np.zeros((self.n_leads - sig.shape[0], sig.shape[1]), dtype=np.float32)
            sig = np.concatenate([sig, pad], axis=0)
        elif sig.shape[0] > self.n_leads:
            sig = sig[: self.n_leads]
        T = sig.shape[-1]
        if T < self.target_length:
            pad = np.zeros((sig.shape[0], self.target_length - T), dtype=np.float32)
            sig = np.concatenate([sig, pad], axis=-1)
        elif T > self.target_length:
            sig = sig[:, : self.target_length]
        return sig

    def __getitem__(self, idx: int) -> dict:
        if self._cache is not None:
            sig = torch.from_numpy(self._cache[idx])
        else:
            sig = torch.from_numpy(np.ascontiguousarray(self._read_record(idx)))
        if self.normalize:
            if self.normalization == "channel_stats":
                sig = ((sig - self._stat_mean) / self._stat_std).clamp(-self.clamp, self.clamp)
            else:
                sig = _normalize_per_lead(sig, clamp=self.clamp)
        if self.augmentations is not None:
            sig = self.augmentations(sig.float())
        row = self.df.iloc[idx]
        label = torch.tensor(row["label"], dtype=torch.float32)
        return {
            "ecg": sig.float(),
            "label": label,
            "idx": idx,
            "ecg_id": int(row["ecg_id"]),
        }


def build_labels(
    ptbxl_root: Path,
    task: str = "super",
) -> tuple[pd.DataFrame, list[str]]:
    task = task.lower()
    assert task in PTBXL_TASKS, f"Unknown task {task!r}; choose one of {PTBXL_TASKS}"
    ptbxl_root = Path(ptbxl_root)
    df = pd.read_csv(ptbxl_root / "ptbxl_database.csv")
    scp = pd.read_csv(ptbxl_root / "scp_statements.csv", index_col=0)
    df["scp_codes"] = df["scp_codes"].apply(ast.literal_eval)

    if task == "super":
        return build_superdiagnostic_labels(ptbxl_root)

    if task == "sub":
        code_to_sub = (
            scp[scp["diagnostic"] == 1]["diagnostic_subclass"]
            .dropna()
            .to_dict()
        )
    elif task == "form":
        form_codes = scp[scp["form"] == 1].index.tolist()
        code_to_sub = {c: c for c in form_codes}
    elif task == "rhythm":
        rhythm_codes = scp[scp["rhythm"] == 1].index.tolist()
        code_to_sub = {c: c for c in rhythm_codes}

    classes = sorted(set(code_to_sub.values()))
    class_to_idx = {c: i for i, c in enumerate(classes)}

    def _to_labels(codes_dict):
        label = [0] * len(classes)
        for code in codes_dict:
            if code in code_to_sub:
                label[class_to_idx[code_to_sub[code]]] = 1
        return label

    df["label"] = df["scp_codes"].apply(_to_labels)
    has_any = df["label"].apply(lambda v: any(v))
    df = df[has_any].reset_index(drop=True)
    return df[["ecg_id", "patient_id", "strat_fold", "filename_hr", "label"]], classes


def build_pretrain_records(
    ptbxl_root: Path,
    folds: tuple = (1, 2, 3, 4, 5, 6, 7, 8),
) -> pd.DataFrame:
    ptbxl_root = Path(ptbxl_root)
    df = pd.read_csv(ptbxl_root / "ptbxl_database.csv")
    df = df[df["strat_fold"].isin(folds)].reset_index(drop=True)
    df["label"] = [[0] * 5] * len(df)
    return df[["ecg_id", "patient_id", "strat_fold", "filename_hr", "label"]]


def _stratified_subsample(
    df: pd.DataFrame,
    fraction: float,
    n_classes: int,
    seed: int,
) -> pd.DataFrame:
    if fraction >= 1.0:
        return df
    rng = np.random.RandomState(seed)
    labels = np.array(df["label"].tolist(), dtype=np.int64)
    chosen = set()
    for c in range(labels.shape[1]):
        pos_idx = np.flatnonzero(labels[:, c] == 1)
        if pos_idx.size == 0:
            continue
        n_take = max(1, int(round(fraction * pos_idx.size)))
        take = rng.choice(pos_idx, size=min(n_take, pos_idx.size), replace=False)
        chosen.update(take.tolist())
    if not chosen:
        return df.head(0).copy()
    idx = sorted(chosen)
    return df.iloc[idx].reset_index(drop=True)


def make_ptbxl_splits(
    ptbxl_root: Path,
    target_length: int = 5000,
    normalize: bool = True,
    cache_in_memory: bool = False,
    task: str = "super",
    train_fraction: float = 1.0,
    seed: int = 0,
    stratified_subsample: bool = True,
    normalization: str = "per_sample_zscore",
    normalization_preset: Optional[str] = None,
    clamp: float = 10.0,
) -> tuple[PTBXLDataset, PTBXLDataset, PTBXLDataset, list[str]]:
    df, classes = build_labels(ptbxl_root, task=task)
    train = df[df["strat_fold"] <= 8].reset_index(drop=True)
    val = df[df["strat_fold"] == 9].reset_index(drop=True)
    test = df[df["strat_fold"] == 10].reset_index(drop=True)

    if train_fraction < 1.0:
        if stratified_subsample:
            train = _stratified_subsample(train, train_fraction, len(classes), seed)
        else:
            n = max(1, int(round(train_fraction * len(train))))
            rng = np.random.RandomState(seed)
            idx = rng.choice(len(train), size=n, replace=False)
            train = train.iloc[idx].reset_index(drop=True)

    kw = dict(
        target_length=target_length,
        normalize=normalize,
        cache_in_memory=cache_in_memory,
        normalization=normalization,
        normalization_preset=normalization_preset,
        clamp=clamp,
    )
    return (
        PTBXLDataset(ptbxl_root, train, **kw),
        PTBXLDataset(ptbxl_root, val, **kw),
        PTBXLDataset(ptbxl_root, test, **kw),
        classes,
    )
