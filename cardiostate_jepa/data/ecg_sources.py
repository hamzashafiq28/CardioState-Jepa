
from math import gcd
from pathlib import Path
from typing import Optional

import h5py
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset

try:
    from scipy.signal import resample_poly
    _HAS_SCIPY = True
except ImportError:
    _HAS_SCIPY = False


def _normalize_per_lead(x: torch.Tensor, clamp: float = 10.0) -> torch.Tensor:
    mean = x.mean(dim=-1, keepdim=True)
    std = x.std(dim=-1, keepdim=True) + 1e-8
    out = (x - mean) / std
    return out.clamp(-clamp, clamp)


def _normalize_with_stats(
    x: torch.Tensor,
    mean: torch.Tensor,
    std: torch.Tensor,
    clamp: float = 5.0,
) -> torch.Tensor:
    return ((x - mean) / std).clamp(-clamp, clamp)


def _resample_500(x: np.ndarray, fs_original: int) -> np.ndarray:
    if fs_original == 500 or fs_original is None:
        return x
    if not _HAS_SCIPY:
        raise RuntimeError("scipy is required for resampling but not installed")
    g = gcd(500, fs_original)
    return resample_poly(x, 500 // g, fs_original // g, axis=-1)


def _fit_length(x: torch.Tensor, target: int) -> torch.Tensor:
    T = x.shape[-1]
    if T == target:
        return x
    if T > target:
        return x[..., :target]
    pad = torch.zeros(*x.shape[:-1], target - T, dtype=x.dtype)
    return torch.cat([x, pad], dim=-1)


class H5ECGDataset(Dataset):
    def __init__(
        self,
        h5_path: Optional[str] = None,
        ecg_key: str = "ecg",
        label_key: Optional[str] = None,
        target_length: int = 5000,
        fs_original: Optional[int] = None,
        augmentations=None,
        normalize: bool = True,
        cache_in_memory: bool = False,
        manifest_csv: Optional[str] = None,
        h5_root: Optional[str] = None,
        n_leads: int = 12,
        normalization: str = "per_sample_zscore",
        normalization_preset: Optional[str] = None,
        clamp: float = 10.0,
    ):
        if (manifest_csv is None) == (h5_path is None):
            raise ValueError("Provide exactly one of manifest_csv or h5_path. "
                             "manifest_csv may be a path or a pandas DataFrame.")

        self.target_length = target_length
        self.fs_original = fs_original
        self.augmentations = augmentations
        self.normalize = normalize
        self.cache_in_memory = cache_in_memory
        self.n_leads = n_leads
        self.label_key = label_key

        assert normalization in {"per_sample_zscore", "channel_stats"}, normalization
        self.normalization = normalization
        self.clamp = clamp
        self._stat_mean: Optional[torch.Tensor] = None
        self._stat_std: Optional[torch.Tensor] = None
        if normalization == "channel_stats":
            if not normalization_preset:
                raise ValueError("normalization='channel_stats' requires normalization_preset, "
                                 "e.g. 'mimic-iv-ecg'.")
            from ..normalization import get_stats
            stats = get_stats(normalization_preset)
            m, s = stats.as_numpy()
            self._stat_mean = torch.from_numpy(m)
            self._stat_std = torch.from_numpy(s)

        self._manifest_mode = manifest_csv is not None
        if self._manifest_mode:
            if isinstance(manifest_csv, pd.DataFrame):
                self.df = manifest_csv.reset_index(drop=True)
            else:
                self.df = pd.read_csv(manifest_csv)
            self.h5_root = Path(h5_root) if h5_root is not None else Path(".")
            self._handles: dict = {}
        else:
            self.h5_path = h5_path
            self.ecg_key = ecg_key
            self._h5 = None
            self._mem = None
            if cache_in_memory:
                with h5py.File(h5_path, "r", libver="latest", swmr=True) as f:
                    self._mem = np.array(f[ecg_key][()])
                    if label_key is not None and label_key in f:
                        self._labels = np.array(f[label_key][()])
                    else:
                        self._labels = None

    def __len__(self) -> int:
        if self._manifest_mode:
            return len(self.df)
        if self._mem is not None:
            return self._mem.shape[0]
        with h5py.File(self.h5_path, "r", libver="latest", swmr=True) as f:
            return f[self.ecg_key].shape[0]

    def __getstate__(self):
        state = self.__dict__.copy()
        if self._manifest_mode:
            state["_handles"] = {}
        else:
            state["_h5"] = None
        return state

    def _file(self, name: str):
        h = self._handles.get(name)
        if h is None:
            h = h5py.File(self.h5_root / name, "r", libver="latest", swmr=True)
            self._handles[name] = h
        return h

    def _load_manifest(self, idx: int) -> tuple[torch.Tensor, int]:
        row = self.df.iloc[idx]
        f = self._file(str(row["h5_file"]))
        arr = f[str(row["h5_key"])][()]
        arr = np.ascontiguousarray(arr, dtype=np.float32)
        if arr.ndim == 1:
            arr = arr[:, None]
        if arr.shape[-1] <= 64 and arr.shape[0] > arr.shape[-1]:
            arr = arr.T
        x = torch.from_numpy(np.ascontiguousarray(arr))
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        if x.shape[0] < self.n_leads:
            pad = torch.zeros(self.n_leads - x.shape[0], x.shape[1])
            x = torch.cat([x, pad], dim=0)
        elif x.shape[0] > self.n_leads:
            x = x[: self.n_leads]
        label = -1
        if "label" in self.df.columns:
            try:
                label = int(row["label"])
            except (ValueError, TypeError):
                label = -1
        return x, label

    def _load_single(self, idx: int) -> tuple[torch.Tensor, int]:
        if self._mem is not None:
            arr = self._mem[idx]
            label = -1
            if self._labels is not None:
                label = int(self._labels[idx])
        else:
            if self._h5 is None:
                self._h5 = h5py.File(self.h5_path, "r", libver="latest", swmr=True)
            arr = self._h5[self.ecg_key][idx]
            label = -1
            if self.label_key is not None and self.label_key in self._h5:
                label = int(self._h5[self.label_key][idx])
        arr = np.asarray(arr, dtype=np.float32)
        if arr.ndim == 2 and arr.shape[0] != self.n_leads and arr.shape[1] == self.n_leads:
            arr = arr.T
        x = torch.from_numpy(np.ascontiguousarray(arr))
        x = torch.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        return x, label

    def __getitem__(self, idx: int) -> dict:
        if self._manifest_mode:
            x, label = self._load_manifest(idx)
        else:
            x, label = self._load_single(idx)

        if self.fs_original is not None and self.fs_original != 500:
            x = torch.from_numpy(
                np.ascontiguousarray(_resample_500(x.numpy(), self.fs_original))
            )

        x = _fit_length(x, self.target_length)
        if self.normalize:
            if self.normalization == "channel_stats":
                x = _normalize_with_stats(x, self._stat_mean, self._stat_std, clamp=self.clamp)
            else:
                x = _normalize_per_lead(x, clamp=self.clamp)
        if self.augmentations is not None:
            x = self.augmentations(x)
        return {"ecg": x.float(), "label": torch.tensor(label, dtype=torch.long), "idx": idx}
