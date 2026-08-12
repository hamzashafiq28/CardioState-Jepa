
from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset


_NATIVE_FS = 125
_LEAD_II_IDX = 1


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    g = gcd(int(fs_in), int(fs_out))
    up, down = int(fs_out) // g, int(fs_in) // g
    return resample_poly(
        x.astype(np.float32, copy=False), up, down,
    ).astype(np.float32, copy=False)


def _fit_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if x.shape[-1] == target_len:
        return x
    if x.shape[-1] > target_len:
        return x[..., :target_len]
    pad = np.zeros(target_len - x.shape[-1], dtype=x.dtype)
    return np.concatenate([x, pad], axis=-1)


def _split_to_folds(split: str) -> list[int]:
    if split == "train":
        return list(range(8))
    if split == "val":
        return [8]
    if split == "test":
        return [9]
    raise ValueError(f"split must be train|val|test; got {split!r}")


class PPGExtPairedDataset(Dataset):

    def __init__(
        self,
        root_dir: str | Path,
        split: str = "train",
        ecg_seconds: float = 10.0,
        ppg_seconds: float = 10.0,
        ecg_fs_target: int = 500,
        ppg_fs_target: int = 200,
        max_records: Optional[int] = None,
        normalize: bool = True,
        windows_at_start: bool = True,
    ):
        super().__init__()
        self.root = Path(root_dir)
        if not self.root.exists():
            raise FileNotFoundError(f"PPG_EXT root not found: {self.root}")
        self.split = split
        self.ecg_seconds = float(ecg_seconds)
        self.ppg_seconds = float(ppg_seconds)
        self.ecg_fs_target = int(ecg_fs_target)
        self.ppg_fs_target = int(ppg_fs_target)
        self.ecg_target_len = int(round(self.ecg_seconds * self.ecg_fs_target))
        self.ppg_target_len = int(round(self.ppg_seconds * self.ppg_fs_target))
        self.normalize = normalize
        self.windows_at_start = bool(windows_at_start)

        self._shard_files = sorted(self.root.glob("shard_*.npy"))
        if not self._shard_files:
            raise RuntimeError(f"no shard_*.npy under {self.root}")

        meta_path = self.root / "metadata.csv"
        if not meta_path.exists():
            raise FileNotFoundError(meta_path)
        keep_folds = _split_to_folds(split)
        meta = pd.read_csv(
            meta_path,
            usecols=["subject_id", "strat_fold"],
            dtype={"subject_id": np.int64, "strat_fold": np.int8},
        )
        if len(meta) == 0:
            raise RuntimeError(f"empty metadata.csv at {meta_path}")
        cum = [0]
        shard_lens = []
        for sf in self._shard_files:
            arr = np.load(sf, mmap_mode="r")
            shard_lens.append(arr.shape[0])
            cum.append(cum[-1] + arr.shape[0])
            del arr
        self._cum = np.asarray(cum, dtype=np.int64)
        total_meta = cum[-1]
        if total_meta != len(meta):
            print(
                f"[PPG_EXT] WARN metadata rows ({len(meta)}) != shard rows "
                f"({total_meta}); using min({len(meta)}, {total_meta}).",
                flush=True,
            )
            meta = meta.iloc[: min(len(meta), total_meta)].reset_index(drop=True)

        mask = meta["strat_fold"].isin(keep_folds).values
        self._global_idx = np.where(mask)[0].astype(np.int64)
        self._subject_ids = meta["subject_id"].values[self._global_idx]
        self._strat_folds = meta["strat_fold"].values[self._global_idx]

        if max_records is not None and len(self._global_idx) > max_records:
            self._global_idx = self._global_idx[: int(max_records)]
            self._subject_ids = self._subject_ids[: int(max_records)]
            self._strat_folds = self._strat_folds[: int(max_records)]

        self._handles: dict[int, np.ndarray] = {}

        print(f"[PPGExtPairedDataset] split={split!r} "
              f"n={len(self._global_idx):,} "
              f"unique_subjects={int(np.unique(self._subject_ids).size):,} "
              f"shards={len(self._shard_files)} "
              f"ecg=({self.ecg_target_len}, fs={self.ecg_fs_target}) "
              f"ppg=({self.ppg_target_len}, fs={self.ppg_fs_target})",
              flush=True)


    def __len__(self) -> int:
        return len(self._global_idx)

    def _resolve(self, idx: int) -> tuple[int, int]:
        g = int(self._global_idx[idx])
        sid = int(np.searchsorted(self._cum, g, side="right") - 1)
        local = g - int(self._cum[sid])
        return sid, local

    def _get_shard(self, sid: int) -> np.ndarray:
        h = self._handles.get(sid)
        if h is None:
            h = np.load(self._shard_files[sid], mmap_mode="r")
            self._handles[sid] = h
        return h

    def _read_window(self, idx: int) -> tuple[np.ndarray, np.ndarray]:
        sid, local = self._resolve(idx)
        shard = self._get_shard(sid)
        row = shard[local].astype(np.float32, copy=False)
        ppg = row[0]
        ecg = row[1]
        return ppg, ecg


    def __getitem__(self, idx: int) -> dict:
        ppg_raw, ecg_raw = self._read_window(idx)

        native_total = ppg_raw.shape[0]
        ecg_native_win = int(round(self.ecg_seconds * _NATIVE_FS))
        ppg_native_win = int(round(self.ppg_seconds * _NATIVE_FS))
        win_native = max(ecg_native_win, ppg_native_win)
        max_start = max(0, native_total - win_native)
        if self.windows_at_start or max_start == 0:
            start = 0
        else:
            start = int(np.random.randint(0, max_start + 1))

        ecg_native = ecg_raw[start:start + ecg_native_win]
        ppg_native = ppg_raw[start:start + ppg_native_win]
        ecg_native = np.nan_to_num(ecg_native, nan=0.0, posinf=0.0, neginf=0.0)
        ppg_native = np.nan_to_num(ppg_native, nan=0.0, posinf=0.0, neginf=0.0)

        ecg_rs = _resample(ecg_native, _NATIVE_FS, self.ecg_fs_target)
        ppg_rs = _resample(ppg_native, _NATIVE_FS, self.ppg_fs_target)
        ecg_rs = _fit_length(ecg_rs, self.ecg_target_len)
        ppg_rs = _fit_length(ppg_rs, self.ppg_target_len)

        if self.normalize:
            mu_e, sd_e = float(ecg_rs.mean()), float(ecg_rs.std()) + 1e-8
            mu_p, sd_p = float(ppg_rs.mean()), float(ppg_rs.std()) + 1e-8
            ecg_rs = (ecg_rs - mu_e) / sd_e
            ppg_rs = (ppg_rs - mu_p) / sd_p

        ecg_12 = np.zeros((12, self.ecg_target_len), dtype=np.float32)
        ecg_12[_LEAD_II_IDX] = ecg_rs.astype(np.float32, copy=False)
        ppg_1 = ppg_rs.astype(np.float32, copy=False).reshape(1, -1)

        from ..physics.anchors import compute_ptt_per_beat
        r_sec, up_sec, _ = compute_ptt_per_beat(
            ecg_rs, ppg_rs, self.ecg_fs_target, self.ppg_fs_target,
        )

        return {
            "ecg": torch.from_numpy(ecg_12),
            "ppg": torch.from_numpy(ppg_1),
            "modality": "paired_ecg_ppg",
            "subject_id": int(self._subject_ids[idx]),
            "strat_fold": int(self._strat_folds[idx]),
            "idx": int(idx),
            "r_peaks_sec": r_sec,
            "ppg_upstrokes_sec": up_sec,
        }


    def __del__(self):
        pass
