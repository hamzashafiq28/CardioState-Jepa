
from __future__ import annotations

import torch
from torch.utils.data import Dataset

_SIGNAL_KEYS = ("ecg", "ppg", "pcg")
_HOP = 7919


class QualityFilteredDataset(Dataset):
    def __init__(self, inner: Dataset, max_retries: int = 8, min_std: float = 1e-4):
        self.inner = inner
        self.max_retries = int(max_retries)
        self.min_std = float(min_std)

    def __len__(self) -> int:
        return len(self.inner)

    def _is_ok(self, item: dict) -> bool:
        for k in _SIGNAL_KEYS:
            x = item.get(k)
            if x is None:
                continue
            t = torch.as_tensor(x).float()
            if not torch.isfinite(t).all():
                return False
            if float(t.std()) < self.min_std:
                return False
        return True

    def __getitem__(self, idx: int) -> dict:
        n = len(self.inner)
        item = self.inner[idx]
        if self._is_ok(item):
            return item
        for r in range(1, self.max_retries + 1):
            j = (idx + r * _HOP) % n
            cand = self.inner[j]
            if self._is_ok(cand):
                return cand
        return item
