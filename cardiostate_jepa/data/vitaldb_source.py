
from __future__ import annotations

import hashlib
import os
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

_LEAD_II = 1

_ECG_TRACK = "SNUADC/ECG_II"
_PPG_TRACK = "SNUADC/PLETH"
_ABP_TRACK = "SNUADC/ART"


def _have_vitaldb() -> bool:
    try:
        import vitaldb

        return True
    except Exception:
        return False


def _resample(x: np.ndarray, fs_in: float, fs_out: float) -> np.ndarray:
    if abs(fs_in - fs_out) < 1e-6:
        return x.astype(np.float32, copy=False)
    from math import gcd

    from scipy.signal import resample_poly

    fs_in_i = int(round(fs_in))
    fs_out_i = int(round(fs_out))
    g = gcd(fs_in_i, fs_out_i)
    up, down = fs_out_i // g, fs_in_i // g
    return resample_poly(x.astype(np.float64), up, down).astype(np.float32)


def _fit_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if x.shape[0] >= target_len:
        return x[:target_len]
    out = np.zeros(target_len, dtype=np.float32)
    out[: x.shape[0]] = x
    return out


def _zscore(x: np.ndarray) -> np.ndarray:
    mu = float(np.nanmean(x))
    sd = float(np.nanstd(x))
    if not np.isfinite(sd) or sd < 1e-6:
        sd = 1.0
    x = (x - mu) / sd
    return np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0).astype(np.float32)


def _bucket(key: str, buckets: int = 100) -> int:
    h = hashlib.sha1(str(key).encode("utf-8")).hexdigest()
    return int(h, 16) % buckets


def _split_buckets(split: str, val_ratio: float, test_ratio: float) -> Tuple[int, int]:
    n_test = int(round(test_ratio * 100))
    n_val = int(round(val_ratio * 100))
    if split == "test":
        return 100 - n_test, 100
    if split == "val":
        return 100 - n_test - n_val, 100 - n_test
    if split == "train":
        return 0, 100 - n_test - n_val
    raise ValueError(f"split must be train/val/test, got {split!r}")


class VitalDBPairedDataset(Dataset):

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
        windows_per_record: int = 20,
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        max_cases: Optional[int] = None,
        windows_at_start: bool = False,
        seed: int = 0,
        require_vitaldb: bool = True,
    ) -> None:
        super().__init__()
        if require_vitaldb and not _have_vitaldb():
            raise ModuleNotFoundError(
                "VitalDB source requires the 'vitaldb' package to parse .vital "
                "files. Install it with `pip install vitaldb`, or disable the "
                "vitaldb source in the data config."
            )
        self.root = Path(root_dir)
        self.vital_dir = self._resolve_vital_dir(self.root)
        self.split = split
        self.ecg_len = int(round(ecg_seconds * ecg_fs_target))
        self.ppg_len = int(round(ppg_seconds * ppg_fs_target))
        self.win_seconds = float(max(ecg_seconds, ppg_seconds))
        self.ecg_fs_target = float(ecg_fs_target)
        self.ppg_fs_target = float(ppg_fs_target)
        self.native_fs = float(native_fs)
        self.windows_per_record = int(windows_per_record)
        self.windows_at_start = bool(windows_at_start)
        self.seed = int(seed)

        self.subject_of: dict = self._load_subject_map(self.root)
        files = sorted(self.vital_dir.glob("*.vital"))
        lo, hi = _split_buckets(split, val_ratio, test_ratio)
        self.files: List[Path] = []
        for f in files:
            sid = self.subject_of.get(self._caseid(f), self._caseid(f))
            if lo <= _bucket(sid) < hi:
                self.files.append(f)
        if max_cases is not None:
            self.files = self.files[:max_cases]
        if not self.files:
            raise RuntimeError(
                f"no VitalDB cases found for split={split!r} under {self.vital_dir}"
            )

    @staticmethod
    def _resolve_vital_dir(root: Path) -> Path:
        for cand in (root / "vital_files", root, root / "1.0.0" / "vital_files"):
            if cand.is_dir() and any(cand.glob("*.vital")):
                return cand
        raise FileNotFoundError(f"no *.vital files found under {root}")

    @staticmethod
    def _caseid(path: Path) -> str:
        stem = path.stem
        try:
            return str(int(stem))
        except ValueError:
            return stem

    def _load_subject_map(self, root: Path) -> dict:
        for cand in (
            root / "clinical_data.csv",
            root / "1.0.0" / "clinical_data.csv",
            root.parent / "clinical_data.csv",
        ):
            if cand.is_file():
                try:
                    import pandas as pd

                    df = pd.read_csv(cand)
                    cols = {c.lower(): c for c in df.columns}
                    if "caseid" in cols and "subjectid" in cols:
                        return {
                            str(int(r[cols["caseid"]])): str(r[cols["subjectid"]])
                            for _, r in df.iterrows()
                            if not np.isnan(r[cols["caseid"]])
                        }
                except Exception:
                    break
        return {}

    def __len__(self) -> int:
        return len(self.files) * self.windows_per_record

    def _read_case(self, path: Path) -> Optional[np.ndarray]:
        key = str(path)
        cache = getattr(self, "_case_cache", None)
        if cache is None:
            cache = self._case_cache = {}
            self._case_order = []
        if key in cache:
            return cache[key]
        try:
            import vitaldb

            vf = vitaldb.VitalFile(str(path), [_ECG_TRACK, _PPG_TRACK])
            arr = vf.to_numpy([_ECG_TRACK, _PPG_TRACK], 1.0 / self.native_fs)
            if arr is None or arr.size == 0:
                return None
            arr = np.asarray(arr, dtype=np.float32)
            cache[key] = arr
            self._case_order.append(key)
            if len(self._case_order) > 4:
                cache.pop(self._case_order.pop(0), None)
            return arr
        except Exception:
            return None

    def __getitem__(self, idx: int) -> dict:
        file_idx = idx // self.windows_per_record
        win_idx = idx % self.windows_per_record
        path = self.files[file_idx]
        rng = np.random.default_rng(self.seed + idx)

        arr = self._read_case(path)
        need = int(round(self.win_seconds * self.native_fs))
        tries = 0
        while (arr is None or arr.shape[0] < need) and tries < 4:
            file_idx = (file_idx + 1) % len(self.files)
            path = self.files[file_idx]
            arr = self._read_case(path)
            tries += 1
        if arr is None or arr.shape[0] < need:
            ecg_raw = np.zeros(need, dtype=np.float32)
            ppg_raw = np.zeros(need, dtype=np.float32)
        else:
            ecg_full = np.nan_to_num(arr[:, 0])
            ppg_full = np.nan_to_num(arr[:, 1])
            max_off = arr.shape[0] - need
            if self.windows_at_start or max_off <= 0:
                off = min(win_idx * need, max(0, max_off))
            else:
                off = int(rng.integers(0, max_off + 1))
            ecg_raw = ecg_full[off : off + need]
            ppg_raw = ppg_full[off : off + need]

        ecg = _zscore(_fit_length(_resample(ecg_raw, self.native_fs, self.ecg_fs_target), self.ecg_len))
        ppg = _zscore(_fit_length(_resample(ppg_raw, self.native_fs, self.ppg_fs_target), self.ppg_len))

        ecg_t = torch.zeros(12, self.ecg_len, dtype=torch.float32)
        ecg_t[_LEAD_II] = torch.from_numpy(ecg)
        ppg_t = torch.from_numpy(ppg).unsqueeze(0)

        r_peaks, upstrokes = self._anchors(ecg, ppg)
        sid = self.subject_of.get(self._caseid(path), self._caseid(path))
        return {
            "ecg": ecg_t,
            "ppg": ppg_t,
            "modality": "paired_ecg_ppg",
            "subject_id": f"vitaldb_{sid}",
            "record_id": f"vitaldb_{path.stem}_w{win_idx}",
            "idx": int(idx),
            "r_peaks_sec": r_peaks,
            "ppg_upstrokes_sec": upstrokes,
        }

    def _anchors(self, ecg: np.ndarray, ppg: np.ndarray) -> Tuple[List[float], List[float]]:
        try:
            from ..physics.anchors import detect_ecg_rpeaks, detect_ppg_upstroke

            r = detect_ecg_rpeaks(ecg, int(self.ecg_fs_target))
            u = detect_ppg_upstroke(ppg, int(self.ppg_fs_target))
            return (
                (np.asarray(r) / self.ecg_fs_target).tolist(),
                (np.asarray(u) / self.ppg_fs_target).tolist(),
            )
        except Exception:
            return [], []


def vitaldb_available(root_dir: str) -> Tuple[bool, str]:
    if not _have_vitaldb():
        return False, "vitaldb package not installed (pip install vitaldb)"
    try:
        VitalDBPairedDataset._resolve_vital_dir(Path(root_dir))
    except Exception as exc:
        return False, str(exc)
    return True, "ok"
