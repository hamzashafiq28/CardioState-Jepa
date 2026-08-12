
from __future__ import annotations

import hashlib
import zipfile
from pathlib import Path
from typing import List, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from .vitaldb_source import _fit_length, _resample, _zscore

_LEAD_II = 1


def senssmart_extract_zip(zip_path: str, out_dir: str, verbose: bool = True) -> str:
    out = Path(out_dir)
    wfdb_dir = out / "WFDB"
    if wfdb_dir.is_dir() and any(wfdb_dir.glob("*_ecg.hea")):
        return str(wfdb_dir)
    out.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path) as zf:
        members = [m for m in zf.namelist() if "/WFDB/" in m and m.endswith((".hea", ".dat"))]
        for i, m in enumerate(members):
            name = m.split("/WFDB/")[-1]
            if not name:
                continue
            target = wfdb_dir / name
            target.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(m) as src, open(target, "wb") as dst:
                dst.write(src.read())
            if verbose and (i + 1) % 400 == 0:
                print(f"[senssmart] extracted {i + 1}/{len(members)}", flush=True)
    return str(wfdb_dir)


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


class SensSmartTriModalDataset(Dataset):

    def __init__(
        self,
        root_dir: Optional[str] = None,
        zip_path: Optional[str] = None,
        split: str = "train",
        *,
        ecg_seconds: float = 10.0,
        ppg_seconds: float = 10.0,
        pcg_seconds: float = 5.0,
        ecg_fs_target: float = 500.0,
        ppg_fs_target: float = 200.0,
        pcg_fs_target: float = 4000.0,
        native_fs: float = 1000.0,
        windows_per_record: int = 6,
        ecg_lead: str = "II",
        ppg_channel: str = "carotid_880nm",
        val_ratio: float = 0.2,
        test_ratio: float = 0.2,
        seed: int = 0,
    ) -> None:
        super().__init__()
        if zip_path and not root_dir:
            root_dir = senssmart_extract_zip(zip_path, str(Path(zip_path).with_suffix("")) + "_extracted")
        self.wfdb_dir = self._resolve_wfdb_dir(Path(root_dir))
        self.native_fs = float(native_fs)
        self.win_native = int(round(max(ecg_seconds, ppg_seconds, pcg_seconds) * native_fs))
        self.ecg_len = int(round(ecg_seconds * ecg_fs_target))
        self.ppg_len = int(round(ppg_seconds * ppg_fs_target))
        self.pcg_len = int(round(pcg_seconds * pcg_fs_target))
        self.ecg_fs_target = float(ecg_fs_target)
        self.ppg_fs_target = float(ppg_fs_target)
        self.pcg_fs_target = float(pcg_fs_target)
        self.windows_per_record = int(windows_per_record)
        self.ecg_lead = ecg_lead
        self.ppg_channel = ppg_channel
        self.seed = int(seed)

        lo, hi = _split_range(split, val_ratio, test_ratio)
        recs = sorted(p.name[: -len("_ecg.hea")] for p in self.wfdb_dir.glob("*_ecg.hea"))
        self.records: List[str] = []
        for r in recs:
            if not all((self.wfdb_dir / f"{r}_{m}.hea").exists() for m in ("ecg", "pcg", "ppg")):
                continue
            subj = r.split("_")[0]
            if lo <= _bucket(subj) < hi:
                self.records.append(r)
        if not self.records:
            raise RuntimeError(f"no SensSmartTech tri-modal records for split={split!r} under {self.wfdb_dir}")
        self._cache: dict = {}

    @staticmethod
    def _resolve_wfdb_dir(root: Path) -> Path:
        for cand in (root, root / "WFDB", root / "senssmarttech-database-of-cardiovascular-signals-synchronously-recorded-by-an-electrocardiograph-phonocardiograph-photoplethysmograph-and-accelerometer-1.0.0" / "WFDB"):
            if cand.is_dir() and any(cand.glob("*_ecg.hea")):
                return cand
        raise FileNotFoundError(f"no SensSmartTech WFDB records under {root}")

    def __len__(self) -> int:
        return len(self.records) * self.windows_per_record

    def _read(self, rec: str):
        if rec in self._cache:
            return self._cache[rec]
        import wfdb

        def _chan(modality: str, want: str) -> np.ndarray:
            r = wfdb.rdrecord(str(self.wfdb_dir / f"{rec}_{modality}"))
            sig = np.nan_to_num(r.p_signal.astype(np.float32))
            names = list(r.sig_name)
            idx = names.index(want) if want in names else 0
            return sig[:, idx]

        ecg = _chan("ecg", self.ecg_lead)
        pcg = _chan("pcg", "pcg")
        ppg = _chan("ppg", self.ppg_channel)
        out = (ecg, pcg, ppg)
        if len(self._cache) > 4:
            self._cache.pop(next(iter(self._cache)))
        self._cache[rec] = out
        return out

    def __getitem__(self, idx: int) -> dict:
        rec = self.records[idx // self.windows_per_record]
        win_idx = idx % self.windows_per_record
        rng = np.random.default_rng(self.seed + idx)
        ecg_n, pcg_n, ppg_n = self._read(rec)
        n = min(len(ecg_n), len(pcg_n), len(ppg_n))
        need = self.win_native
        if n <= need:
            off = 0
        else:
            offs = np.linspace(0, n - need, self.windows_per_record).astype(int)
            off = int(offs[win_idx])
        sl = slice(off, off + need)
        ecg = _zscore(_fit_length(_resample(ecg_n[sl], self.native_fs, self.ecg_fs_target), self.ecg_len))
        ppg = _zscore(_fit_length(_resample(ppg_n[sl], self.native_fs, self.ppg_fs_target), self.ppg_len))
        pcg = _zscore(_fit_length(_resample(pcg_n[sl], self.native_fs, self.pcg_fs_target), self.pcg_len))

        ecg_t = torch.zeros(12, self.ecg_len, dtype=torch.float32)
        ecg_t[_LEAD_II] = torch.from_numpy(ecg)
        r_peaks, s1, upstrokes = self._anchors(ecg, pcg, ppg)
        subj = rec.split("_")[0]
        return {
            "ecg": ecg_t,
            "ppg": torch.from_numpy(ppg).unsqueeze(0),
            "pcg": torch.from_numpy(pcg).unsqueeze(0),
            "modality": "tri_ecg_ppg_pcg",
            "subject_id": f"senssmart_{subj}",
            "record_id": f"senssmart_{rec}_w{win_idx}",
            "idx": int(idx),
            "r_peaks_sec": r_peaks,
            "s1_times_sec": s1,
            "ppg_upstrokes_sec": upstrokes,
        }

    def _anchors(self, ecg, pcg, ppg):
        try:
            from ..physics.anchors import detect_ecg_rpeaks, detect_pcg_s1, detect_ppg_upstroke

            r = (np.asarray(detect_ecg_rpeaks(ecg, int(self.ecg_fs_target))) / self.ecg_fs_target).tolist()
            s = (np.asarray(detect_pcg_s1(pcg, int(self.pcg_fs_target))) / self.pcg_fs_target).tolist()
            u = (np.asarray(detect_ppg_upstroke(ppg, int(self.ppg_fs_target))) / self.ppg_fs_target).tolist()
            return r, s, u
        except Exception:
            return [], [], []
