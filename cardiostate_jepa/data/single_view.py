
from __future__ import annotations

from torch.utils.data import Dataset


class SingleModalityView(Dataset):
    _ANCHORS = ("r_peaks_sec", "s1_times_sec", "ppg_upstrokes_sec")

    def __init__(self, inner: Dataset, extract: str):
        if extract not in ("ecg", "ppg", "pcg"):
            raise ValueError(f"extract must be ecg|ppg|pcg, got {extract!r}")
        self.inner = inner
        self.extract = extract

    def __len__(self) -> int:
        return len(self.inner)

    def __getitem__(self, idx: int) -> dict:
        it = self.inner[idx]
        if self.extract not in it or it[self.extract] is None:
            raise KeyError(
                f"inner source has no {self.extract!r} channel (keys={list(it)}) — "
                f"check the single_view `extract` matches the paired source.")
        out = {"ecg": it[self.extract]}
        if "label" in it:
            out["label"] = it["label"]
        for k in self._ANCHORS:
            if k in it:
                out[k] = it[k]
        out["ecg_id"] = it.get("subject_id", it.get("record_id", idx))
        return out
