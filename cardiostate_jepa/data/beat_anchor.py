from __future__ import annotations

from typing import Optional

import numpy as np
import torch
from torch.utils.data import Dataset

from ..physics.anchors import detect_anchors

_ANCHOR_KEY = {"ecg": "r_peaks_sec", "ppg": "ppg_upstrokes_sec", "pcg": "s1_times_sec"}


class BeatAnchoredDataset(Dataset):
    """Wrap a unimodal dataset and attach per-window beat anchor times (seconds).

    Unimodal sources (mimic/ptbxl ECG, pulselm/mimic PPG, circor PCG) ship no
    anchors, so the model's beat-level masking silently falls back to random.
    This wrapper detects beats on each window with the same detectors used for
    the physics anchors (R-peaks / PPG upstrokes / S1) and writes them under the
    modality's anchor key, which CanonicalCollator -> _beat_token_idx already
    consume. Opt-in via `detect_beats: true`; the random-mask path is untouched.

    Signal is read from item["ecg"] (the repo's unimodal signal key) at `fs`
    (the source's target rate, == sampling_rates fed to the model, so the
    seconds -> token mapping is consistent).
    """

    def __init__(self, inner: Dataset, modality: str, fs: float,
                 signal_key: str = "ecg", lead_idx: Optional[int] = None,
                 cache_path: Optional[str] = None):
        if modality not in _ANCHOR_KEY:
            raise ValueError(f"beat_anchored supports ecg|ppg|pcg, got {modality!r}")
        if not fs or fs <= 0:
            raise ValueError(f"beat_anchored needs a positive fs, got {fs!r}")
        self.inner = inner
        self.modality = modality
        self.fs = int(round(fs))
        self.signal_key = signal_key
        self.lead_idx = lead_idx
        self.anchor_key = _ANCHOR_KEY[modality]
        # optional precomputed cache: list indexed by idx, each entry = [anchor times (s)].
        # windows are deterministic per idx (first-crop), so this is exact. Missing entry
        # -> fall back to live detection.
        self._cache = None
        if cache_path:
            import os
            import pickle
            if os.path.exists(cache_path):
                with open(cache_path, "rb") as f:
                    self._cache = pickle.load(f)
                print(f"[beat_anchored] loaded {len(self._cache)} cached anchors <- {cache_path}", flush=True)

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int) -> dict:
        item = self.inner[idx]
        if self._cache is not None and 0 <= idx < len(self._cache) and self._cache[idx] is not None:
            item[self.anchor_key] = self._cache[idx]      # precomputed -> no detection
            return item
        sig = item.get(self.signal_key)
        if sig is not None:
            arr = sig.detach().cpu().numpy() if torch.is_tensor(sig) else np.asarray(sig)
            if arr.ndim == 2:
                li = self.lead_idx
                if li is None:
                    li = 1 if (self.modality == "ecg" and arr.shape[0] > 1) else 0
                arr1d = arr[li]
            else:
                arr1d = arr
            samples = detect_anchors(np.ascontiguousarray(arr1d), fs=self.fs, modality=self.modality)
            item[self.anchor_key] = (samples.astype(np.float64) / float(self.fs)).tolist()
        return item

    def __getattr__(self, name):
        # delegate anything we don't define (e.g. canonical_collate) to the inner ds
        return getattr(self.__dict__["inner"], name)
