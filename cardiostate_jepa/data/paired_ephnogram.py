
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


_INNER_ROOT = "ephnogram-a-simultaneous-electrocardiogram-and-phonocardiogram-database-1.0.0"
_FS_NATIVE = 8000
_LEAD_II_IDX = 1
_N_LEADS = 12


def _subject_bucket(sid: str, buckets: int = 100) -> int:
    return int(hashlib.sha1(str(sid).encode("utf-8")).hexdigest(), 16) % buckets


def ephnogram_extract_zip(
    zip_path: str | Path,
    out_dir: str | Path,
    verbose: bool = True,
) -> Path:
    zip_path = Path(zip_path)
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    n_total, n_extracted, n_skipped = 0, 0, 0
    with zipfile.ZipFile(zip_path) as zf:
        for info in zf.infolist():
            if info.is_dir():
                continue
            name = info.filename
            if not (name.endswith(".hea") or name.endswith(".dat") or
                    name.endswith("ECGPCGSpreadsheet.csv")):
                continue
            n_total += 1
            rel = name.split("/", 1)[1] if "/" in name else name
            dst = out_dir / rel
            if dst.exists() and dst.stat().st_size == info.file_size:
                n_skipped += 1
                continue
            dst.parent.mkdir(parents=True, exist_ok=True)
            with zf.open(info) as src, open(dst, "wb") as out:
                out.write(src.read())
            n_extracted += 1
            if verbose and n_extracted % 20 == 0:
                print(f"[ephnogram_extract_zip] {n_extracted} extracted…",
                      flush=True)
    if verbose:
        print(f"[ephnogram_extract_zip] done. {n_total} files matched, "
              f"{n_extracted} extracted, {n_skipped} skipped (already present).",
              flush=True)
    return out_dir



def _parse_hea(hea_path: Path) -> dict:
    with open(hea_path) as f:
        lines = [l.rstrip("\n") for l in f if l and not l.startswith("#")]
    head = lines[0].split()
    n_signals = int(head[1])
    fs = int(float(head[2]))
    n_samples = int(head[3])
    gains: list[float] = []
    names: list[str] = []
    for i in range(1, 1 + n_signals):
        toks = lines[i].split()
        gain_field = toks[2]
        gain = float(gain_field.split("(")[0].split("/")[0])
        gains.append(gain if gain != 0 else 1.0)
        names.append(toks[-1] if len(toks) >= 9 else f"ch{i - 1}")
    return {
        "n_signals": n_signals, "fs": fs, "n_samples": n_samples,
        "gains": gains, "channel_names": names,
    }


def _read_dat_window(
    dat_path: Path,
    n_signals: int,
    sample_from: int,
    sample_to: int,
    gains: list[float],
) -> np.ndarray:
    nbytes_per_sample = 2 * n_signals
    n_to_read = sample_to - sample_from
    with open(dat_path, "rb") as f:
        f.seek(sample_from * nbytes_per_sample)
        raw = f.read(n_to_read * nbytes_per_sample)
    arr = np.frombuffer(raw, dtype="<i2").astype(np.float32)
    arr = arr.reshape(-1, n_signals)
    g = np.asarray(gains, dtype=np.float32)
    arr = arr / g[None, :]
    return arr



def _load_manifest(extracted_root: Path) -> pd.DataFrame:
    csv = extracted_root / "ECGPCGSpreadsheet.csv"
    if not csv.exists():
        raise FileNotFoundError(
            f"{csv} not found. Did you run ephnogram_extract_zip(...)?"
        )
    df = pd.read_csv(csv)
    df.columns = [str(c).strip() for c in df.columns]
    rename = {
        "Record Name": "record_id",
        "Subject ID": "subject_id",
        "Record Duration (min)": "duration_min",
        "Recording Scenario": "scenario",
        "Num Channels": "n_channels",
        "ECG Notes": "ecg_notes",
        "PCG Notes": "pcg_notes",
    }
    df = df.rename(columns={k: v for k, v in rename.items() if k in df.columns})
    keep = [c for c in (
        "record_id", "subject_id", "duration_min", "scenario",
        "n_channels", "ecg_notes", "pcg_notes",
    ) if c in df.columns]
    df = df[keep].copy()
    df = df.dropna(subset=["record_id"]).reset_index(drop=True)
    df["record_id"] = df["record_id"].astype(str).str.strip()
    df["subject_id"] = df["subject_id"].astype(str).str.strip()
    return df



class EphnogramPairedDataset(Dataset):

    def __init__(
        self,
        extracted_root: str | Path,
        split: str = "train",
        ecg_seconds: float = 10.0,
        pcg_seconds: float = 5.0,
        ecg_fs_target: int = 500,
        pcg_fs_target: int = 4000,
        windows_per_record: int = 30,
        seed: int = 0,
        train_ratio: float = 0.60,
        val_ratio: float = 0.20,
        buckets: int = 100,
        skip_short_records: bool = True,
        normalize: bool = True,
        eval_windows_per_record: int = 1,
    ):
        super().__init__()
        self.root = Path(extracted_root)
        self.wfdb_dir = self.root / "WFDB"
        if not self.wfdb_dir.exists():
            raise FileNotFoundError(
                f"WFDB directory missing: {self.wfdb_dir}. Did you run "
                f"ephnogram_extract_zip(...)?"
            )
        if split not in ("train", "val", "test"):
            raise ValueError(f"split must be train|val|test; got {split!r}")
        self.split = split
        self.ecg_seconds = float(ecg_seconds)
        self.pcg_seconds = float(pcg_seconds)
        self.target_seconds = max(self.ecg_seconds, self.pcg_seconds)
        self.ecg_fs_target = int(ecg_fs_target)
        self.pcg_fs_target = int(pcg_fs_target)
        self.windows_per_record = int(windows_per_record)
        self.eval_windows_per_record = max(1, int(eval_windows_per_record))
        self.normalize = normalize
        self.rng = np.random.RandomState(seed)

        meta = _load_manifest(self.root)
        present = []
        for _, row in meta.iterrows():
            hea = self.wfdb_dir / f"{row['record_id']}.hea"
            dat = self.wfdb_dir / f"{row['record_id']}.dat"
            if hea.exists() and dat.exists():
                present.append(row)
        meta = pd.DataFrame(present).reset_index(drop=True)
        if meta.empty:
            raise RuntimeError(
                f"No EPHNOGRAM records found under {self.wfdb_dir}. "
                f"Re-run ephnogram_extract_zip(...)?"
            )

        meta["_bucket"] = meta["subject_id"].map(
            lambda s: _subject_bucket(s, buckets)
        )
        n_train_b = int(round(train_ratio * buckets))
        n_val_b = int(round(val_ratio * buckets))
        if split == "train":
            mask = meta["_bucket"] < n_train_b
        elif split == "val":
            mask = (meta["_bucket"] >= n_train_b) & \
                   (meta["_bucket"] < n_train_b + n_val_b)
        else:
            mask = meta["_bucket"] >= n_train_b + n_val_b
        meta = meta[mask].drop(columns=["_bucket"]).reset_index(drop=True)

        records = []
        for _, row in meta.iterrows():
            try:
                hdr = _parse_hea(self.wfdb_dir / f"{row['record_id']}.hea")
            except Exception as e:
                print(f"[ephnogram] skipping {row['record_id']}: {e}",
                      flush=True)
                continue
            dur_sec = hdr["n_samples"] / hdr["fs"]
            if skip_short_records and dur_sec < self.target_seconds + 0.5:
                continue
            records.append({
                "record_id": row["record_id"],
                "subject_id": row["subject_id"],
                "scenario": row.get("scenario", ""),
                "fs": hdr["fs"],
                "n_samples": hdr["n_samples"],
                "n_signals": hdr["n_signals"],
                "gains": hdr["gains"],
                "channel_names": hdr["channel_names"],
                "duration_sec": dur_sec,
            })
        if not records:
            raise RuntimeError(
                f"No EPHNOGRAM records ≥ {self.target_seconds}s in split "
                f"{split!r}. Lower target_seconds?"
            )
        self.records = records

    def _wpr(self) -> int:
        return self.windows_per_record if self.split == "train" else self.eval_windows_per_record

    def __len__(self) -> int:
        return len(self.records) * self._wpr()

    def _pick_offset_samples(self, rec: dict, idx: int) -> int:
        window_samples = int(self.target_seconds * rec["fs"])
        max_start = max(0, rec["n_samples"] - window_samples - 1)
        if self.split == "train":
            return int(self.rng.randint(0, max_start + 1))
        wpr = self.eval_windows_per_record
        if wpr <= 1:
            return max_start // 2
        slot = idx % wpr
        return int(round(np.linspace(0, max_start, wpr)[slot]))

    def __getitem__(self, idx: int) -> dict:
        wpr = self._wpr()
        rec_idx = idx // wpr
        rec = self.records[rec_idx]
        offset = self._pick_offset_samples(rec, idx)
        ecg_native = int(self.ecg_seconds * rec["fs"])
        pcg_native = int(self.pcg_seconds * rec["fs"])

        sig = _read_dat_window(
            self.wfdb_dir / f"{rec['record_id']}.dat",
            n_signals=rec["n_signals"],
            sample_from=offset,
            sample_to=offset + ecg_native,
            gains=rec["gains"],
        )

        ecg_idxs = [i for i, n in enumerate(rec["channel_names"])
                    if n.upper().startswith("ECG")]
        pcg_idxs = [i for i, n in enumerate(rec["channel_names"])
                    if n.upper().startswith("PCG") and "2" not in n]
        if not ecg_idxs or not pcg_idxs:
            ecg_idxs = [0]
            pcg_idxs = [1] if rec["n_signals"] > 1 else [0]
        ecg_raw = sig[:, ecg_idxs[0]]
        pcg_raw = sig[:pcg_native, pcg_idxs[0]]

        ecg = _resample(ecg_raw, rec["fs"], self.ecg_fs_target)
        pcg = _resample(pcg_raw, rec["fs"], self.pcg_fs_target)

        n_ecg = int(self.ecg_seconds * self.ecg_fs_target)
        n_pcg = int(self.pcg_seconds * self.pcg_fs_target)
        ecg = _fit_length(ecg, n_ecg)
        pcg = _fit_length(pcg, n_pcg)

        if self.normalize:
            ecg = (ecg - ecg.mean()) / (ecg.std() + 1e-8)
            pcg = (pcg - pcg.mean()) / (pcg.std() + 1e-8)

        ecg_12 = np.zeros((_N_LEADS, n_ecg), dtype=np.float32)
        ecg_12[_LEAD_II_IDX] = ecg.astype(np.float32, copy=False)
        pcg_1 = pcg.astype(np.float32, copy=False).reshape(1, -1)

        from ..physics.anchors import detect_ecg_rpeaks, detect_pcg_s1
        r_idx = detect_ecg_rpeaks(ecg, self.ecg_fs_target)
        s1_idx = detect_pcg_s1(pcg, self.pcg_fs_target)
        r_peaks_sec = (r_idx.astype(np.float32) / float(self.ecg_fs_target)).tolist()
        s1_times_sec = (s1_idx.astype(np.float32) / float(self.pcg_fs_target)).tolist()

        return {
            "ecg": torch.from_numpy(ecg_12),
            "pcg": torch.from_numpy(pcg_1),
            "modality": "paired_ecg_pcg",
            "record_id": rec["record_id"],
            "subject_id": rec["subject_id"],
            "offset_sec": float(offset / rec["fs"]),
            "r_peaks_sec": r_peaks_sec,
            "s1_times_sec": s1_times_sec,
        }


def _resample(x: np.ndarray, fs_in: int, fs_out: int) -> np.ndarray:
    if fs_in == fs_out:
        return x.astype(np.float32, copy=False)
    from math import gcd
    from scipy.signal import resample_poly
    g = gcd(int(fs_in), int(fs_out))
    up = int(fs_out) // g
    down = int(fs_in) // g
    return resample_poly(x.astype(np.float32, copy=False), up, down).astype(
        np.float32, copy=False
    )


def _fit_length(x: np.ndarray, target_len: int) -> np.ndarray:
    if x.shape[-1] == target_len:
        return x
    if x.shape[-1] > target_len:
        return x[..., :target_len]
    pad = target_len - x.shape[-1]
    return np.concatenate([x, np.zeros(pad, dtype=x.dtype)], axis=-1)
