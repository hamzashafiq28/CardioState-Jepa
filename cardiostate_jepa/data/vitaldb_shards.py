
from __future__ import annotations

import hashlib
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .vitaldb_source import _fit_length, _resample, _zscore

_LEAD_II = 1


def _bucket(key: str, buckets: int = 100) -> int:
    return int(hashlib.sha1(str(key).encode()).hexdigest(), 16) % buckets


def _split_range(split: str, val_ratio: float, test_ratio: float):
    n_test = int(round(test_ratio * 100))
    n_val = int(round(val_ratio * 100))
    if split == "test":
        return 100 - n_test, 100
    if split == "val":
        return 100 - n_test - n_val, 100 - n_test
    if split == "train":
        return 0, 100 - n_test - n_val
    raise ValueError(split)


class VitalDBShardDataset(Dataset):
    def __init__(
        self,
        root_dir: str,
        split: str = "train",
        *,
        ecg_seconds: float = 10.0,
        ppg_seconds: float = 10.0,
        ecg_fs_target: float = 500.0,
        ppg_fs_target: float = 200.0,
        native_fs: float = 500.0,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        max_records: Optional[int] = None,
    ) -> None:
        super().__init__()
        import pandas as pd

        self.root = Path(root_dir)
        meta_path = self.root / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(
                f"VitalDB shard manifest missing: {meta_path}. Run "
                f"`python -m cardiostate_jepa.scripts.prepare_vitaldb --out {root_dir}` first."
            )
        self.native_fs = float(native_fs)
        self.ecg_len = int(round(ecg_seconds * ecg_fs_target))
        self.ppg_len = int(round(ppg_seconds * ppg_fs_target))
        self.ecg_fs_target = float(ecg_fs_target)
        self.ppg_fs_target = float(ppg_fs_target)

        meta = pd.read_csv(meta_path)
        lo, hi = _split_range(split, val_ratio, test_ratio)
        meta = meta[meta["subject_id"].map(lambda s: lo <= _bucket(s) < hi)].reset_index(drop=True)
        if max_records is not None:
            meta = meta.iloc[:max_records].reset_index(drop=True)
        if len(meta) == 0:
            raise RuntimeError(f"no VitalDB shard windows for split={split!r}")
        self.meta = meta
        self._shard_cache: dict = {}

    def __len__(self) -> int:
        return len(self.meta)

    def _shard(self, name: str) -> np.ndarray:
        arr = self._shard_cache.get(name)
        if arr is None:
            arr = np.load(self.root / name, mmap_mode="r")
            self._shard_cache[name] = arr
        return arr

    def __getitem__(self, idx: int) -> dict:
        row = self.meta.iloc[idx]
        shard = self._shard(row["shard"])
        win = np.asarray(shard[int(row["row"])], dtype=np.float32)
        ecg_raw, ppg_raw = win[0], win[1]

        ecg = _zscore(_fit_length(_resample(ecg_raw, self.native_fs, self.ecg_fs_target), self.ecg_len))
        ppg = _zscore(_fit_length(_resample(ppg_raw, self.native_fs, self.ppg_fs_target), self.ppg_len))
        ecg_t = torch.zeros(12, self.ecg_len, dtype=torch.float32)
        ecg_t[_LEAD_II] = torch.from_numpy(ecg)
        ppg_t = torch.from_numpy(ppg).unsqueeze(0)

        r_peaks, upstrokes = self._anchors(ecg, ppg)
        return {
            "ecg": ecg_t,
            "ppg": ppg_t,
            "modality": "paired_ecg_ppg",
            "subject_id": f"vitaldb_{row['subject_id']}",
            "record_id": f"vitaldb_{row['caseid']}_{idx}",
            "idx": int(idx),
            "r_peaks_sec": r_peaks,
            "ppg_upstrokes_sec": upstrokes,
        }

    def _anchors(self, ecg: np.ndarray, ppg: np.ndarray):
        try:
            from ..physics.anchors import detect_ecg_rpeaks, detect_ppg_upstroke

            r = detect_ecg_rpeaks(ecg, int(self.ecg_fs_target))
            u = detect_ppg_upstroke(ppg, int(self.ppg_fs_target))
            return (np.asarray(r) / self.ecg_fs_target).tolist(), (np.asarray(u) / self.ppg_fs_target).tolist()
        except Exception:
            return [], []
