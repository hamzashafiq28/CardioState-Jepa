
from __future__ import annotations

from math import gcd
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import torch
from torch.utils.data import Dataset


def _resample_1d(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float32, copy=False)
    from scipy.signal import resample_poly
    g = gcd(int(fs_in), int(fs_out))
    up = int(fs_out) // g
    down = int(fs_in) // g
    return resample_poly(
        x.astype(np.float32, copy=False), up, down
    ).astype(np.float32, copy=False)


def _fit_length(x: np.ndarray, target: int) -> np.ndarray:
    if x.shape[-1] == target:
        return x
    if x.shape[-1] > target:
        return x[..., :target]
    pad = target - x.shape[-1]
    return np.concatenate([x, np.zeros(pad, dtype=x.dtype)], axis=-1)


class SignalH5Dataset(Dataset):

    def __init__(
        self,
        h5_path: str | Path,
        fs_source: int = 125,
        fs_target: int = 200,
        target_seconds: float = 10.0,
        normalize: bool = True,
        max_records: Optional[int] = None,
        signal_key: str = "ppg",
        subject_key: str = "subject_idx",
        verbose: bool = True,
    ):
        super().__init__()
        self.h5_path = str(h5_path)
        if not Path(self.h5_path).exists():
            raise FileNotFoundError(f"PPG H5 not found: {self.h5_path}")
        self.fs_source = int(fs_source)
        self.fs_target = int(fs_target)
        self.target_seconds = float(target_seconds)
        self.target_length = int(round(self.target_seconds * self.fs_target))
        self.normalize = normalize
        self.signal_key = signal_key
        self.subject_key = subject_key

        with h5py.File(self.h5_path, "r") as f:
            if signal_key in f and isinstance(f[signal_key], h5py.Dataset):
                ds = f[signal_key]
                if ds.ndim < 2:
                    raise ValueError(
                        f"stacked layout expects (N, T) dataset; "
                        f"got shape {ds.shape}"
                    )
                self.layout = "stacked"
                n_records = ds.shape[0]
                self.has_subject = subject_key in f
            else:
                keys = list(f.keys())
                self.layout = "keyed"
                self.record_keys = sorted(
                    k for k in keys
                    if isinstance(f[k], h5py.Dataset) and f[k].ndim >= 1
                )
                n_records = len(self.record_keys)
                self.has_subject = False

        if max_records is not None and n_records > max_records:
            n_records = int(max_records)
        self._n_records = n_records
        self._h5: Optional[h5py.File] = None
        if verbose:
            print(f"[SignalH5Dataset] {self.h5_path}", flush=True)
            print(f"  layout={self.layout!r}  records={self._n_records}", flush=True)
            print(f"  resample {self.fs_source}→{self.fs_target} Hz, "
                  f"target_length={self.target_length}", flush=True)

    def __len__(self) -> int:
        return self._n_records

    def _open(self) -> h5py.File:
        if self._h5 is None:
            self._h5 = h5py.File(self.h5_path, "r")
        return self._h5

    def _read_signal(self, idx: int) -> tuple[np.ndarray, int]:
        f = self._open()
        if self.layout == "stacked":
            sig = f[self.signal_key][idx]
            if self.has_subject:
                sid_arr = np.asarray(f[self.subject_key][idx])
                sid = int(sid_arr.flat[0]) if sid_arr.size > 0 else 0
            else:
                sid = 0
        else:
            key = self.record_keys[idx]
            sig = f[key][...]
            sid = 0
        sig = np.asarray(sig, dtype=np.float32)
        if sig.ndim > 1:
            sig = sig[..., 0] if sig.shape[-1] == 1 else sig[..., 0]
        sig = np.nan_to_num(sig, nan=0.0, posinf=0.0, neginf=0.0)
        return sig, sid

    def __getitem__(self, idx: int) -> dict:
        sig, sid = self._read_signal(idx)
        sig = _resample_1d(sig, self.fs_source, self.fs_target)
        sig = _fit_length(sig, self.target_length)
        sig_t = torch.from_numpy(np.ascontiguousarray(sig)).float().unsqueeze(0)
        if self.normalize:
            mu = sig_t.mean()
            sd = sig_t.std() + 1e-8
            sig_t = (sig_t - mu) / sd
        return {
            "ecg": sig_t,
            "idx": idx,
            "ecg_id": sid,
        }

    def __del__(self):
        try:
            if getattr(self, "_h5", None) is not None:
                self._h5.close()
        except Exception:
            pass
