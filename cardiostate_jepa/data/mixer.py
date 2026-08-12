
from __future__ import annotations

from typing import Iterable, Optional

import numpy as np
import torch
from torch.utils.data import DataLoader


def per_modality_collate_factory(modality: str, mask_collator):
    def _collate_single(batch):
        out = mask_collator(batch)
        out["modality"] = modality
        return out

    if modality == "paired_ecg_pcg":
        second_key = "pcg"
    elif modality == "paired_ecg_ppg":
        second_key = "ppg"
    else:
        second_key = None

    def _collate_paired(batch):
        out = {
            "ecg": torch.stack([b["ecg"] for b in batch], dim=0),
            second_key: torch.stack([b[second_key] for b in batch], dim=0),
            "modality": modality,
            "subject_id": [b.get("subject_id") for b in batch],
        }
        if all("record_id" in b for b in batch):
            out["record_id"] = [b["record_id"] for b in batch]
        if all("r_peaks_sec" in b for b in batch):
            out["r_peaks_sec"] = [b["r_peaks_sec"] for b in batch]
        if all("s1_times_sec" in b for b in batch):
            out["s1_times_sec"] = [b["s1_times_sec"] for b in batch]
        if all("ppg_upstrokes_sec" in b for b in batch):
            out["ppg_upstrokes_sec"] = [b["ppg_upstrokes_sec"] for b in batch]
        return out

    return _collate_paired if modality.startswith("paired") else _collate_single


class ModalityMixerSampler:

    def __init__(
        self,
        loaders: dict[str, DataLoader],
        weights: dict[str, float],
        steps_per_epoch: int,
        seed: int = 0,
    ):
        if not loaders:
            raise ValueError("ModalityMixerSampler requires ≥ 1 loader")
        self.loaders = loaders
        self.modalities = list(loaders.keys())
        w = np.array(
            [float(weights.get(m, 1.0)) for m in self.modalities],
            dtype=np.float64,
        )
        s = w.sum()
        if s <= 0:
            raise ValueError(f"non-positive total weight: {w}")
        self.weights = w / s
        self.steps_per_epoch = int(steps_per_epoch)
        self.rng = np.random.RandomState(seed)
        self._iters = {m: iter(loader) for m, loader in self.loaders.items()}

    def _next_from(self, modality: str):
        try:
            return next(self._iters[modality])
        except StopIteration:
            self._iters[modality] = iter(self.loaders[modality])
            return next(self._iters[modality])

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            m_idx = int(self.rng.choice(len(self.modalities), p=self.weights))
            modality = self.modalities[m_idx]
            yield self._next_from(modality)

    def __len__(self) -> int:
        return self.steps_per_epoch
