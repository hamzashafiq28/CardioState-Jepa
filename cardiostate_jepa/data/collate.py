
from __future__ import annotations

from typing import Dict, List, Optional, Sequence

import torch

from .schemas import MODALITIES, MultimodalBatch

_PAIRED_KEYS = {
    "paired_ecg_ppg": ("ecg", "ppg"),
    "paired_ecg_pcg": ("ecg", "pcg"),
    "paired_ppg_pcg": ("ppg", "pcg"),
    "tri_ecg_ppg_pcg": ("ecg", "ppg", "pcg"),
}


def _subject(item: dict, fallback: int) -> str:
    for k in ("subject_id", "record_id", "ecg_id"):
        if k in item and item[k] is not None:
            return str(item[k])
    return str(fallback)


def _record(item: dict, fallback: int) -> str:
    for k in ("record_id", "idx", "ecg_id"):
        if k in item and item[k] is not None:
            return str(item[k])
    return str(fallback)


def _time_vector(length: int, fs: float, batch: int) -> torch.Tensor:
    t = torch.arange(length, dtype=torch.float32) / max(fs, 1e-6)
    return t.unsqueeze(0).expand(batch, -1).contiguous()


def to_canonical_batch(
    items: Sequence[dict],
    modality: str,
    fs_map: Dict[str, float],
    dataset_id: str,
    label_key: str = "label",
) -> MultimodalBatch:
    b = len(items)
    signals: Dict[str, Optional[torch.Tensor]] = {m: None for m in MODALITIES}
    available: Dict[str, torch.Tensor] = {
        m: torch.zeros(b, dtype=torch.bool) for m in MODALITIES
    }
    sampling_rates: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    timestamps: Dict[str, Optional[torch.Tensor]] = {m: None for m in MODALITIES}

    if modality in MODALITIES:
        present = {modality: "ecg"}
    elif modality in _PAIRED_KEYS:
        present = {m: m for m in _PAIRED_KEYS[modality]}
    else:
        raise ValueError(f"unknown source modality {modality!r}")

    for phys_mod, dict_key in present.items():
        stacked = torch.stack([items[i][dict_key].float() for i in range(b)], dim=0)
        signals[phys_mod] = stacked
        available[phys_mod] = torch.ones(b, dtype=torch.bool)
        fs = float(fs_map.get(phys_mod, 0.0))
        sampling_rates[phys_mod] = fs
        timestamps[phys_mod] = _time_vector(stacked.shape[-1], fs, b)

    subject_id = [_subject(items[i], i) for i in range(b)]
    record_id = [_record(items[i], i) for i in range(b)]
    sample_id = [f"{dataset_id}:{record_id[i]}" for i in range(b)]
    dataset_ids = [dataset_id] * b

    labels: Dict[str, torch.Tensor] = {}
    if all(label_key in items[i] for i in range(b)):
        try:
            labels[label_key] = torch.stack(
                [torch.as_tensor(items[i][label_key]) for i in range(b)], dim=0
            )
        except Exception:
            pass

    anchors: Dict[str, List] = {}
    for akey in ("r_peaks_sec", "s1_times_sec", "ppg_upstrokes_sec"):
        if any(akey in items[i] for i in range(b)):
            anchors[akey] = [items[i].get(akey, []) for i in range(b)]

    return MultimodalBatch(
        signals=signals,
        available=available,
        sampling_rates=sampling_rates,
        timestamps=timestamps,
        subject_id=subject_id,
        record_id=record_id,
        dataset_id=dataset_ids,
        sample_id=sample_id,
        labels=labels,
        anchors=anchors,
        metadata={"modality_tag": modality, "dataset_id": dataset_id},
    )


class CanonicalCollator:

    def __init__(
        self,
        modality: str,
        fs_map: Dict[str, float],
        dataset_id: str,
        label_key: str = "label",
        augment: dict | None = None,
    ) -> None:
        self.modality = modality
        self.fs_map = dict(fs_map)
        self.dataset_id = dataset_id
        self.label_key = label_key
        self._augmenter = None
        if augment and augment.get("enabled", True):
            from .augment_pipeline import ModalityAugmenter

            self._augmenter = ModalityAugmenter(self.fs_map, augment)

    def __call__(self, items: Sequence[dict]) -> MultimodalBatch:
        batch = to_canonical_batch(
            items, self.modality, self.fs_map, self.dataset_id, self.label_key
        )
        if self._augmenter is not None:
            clean: dict = {}
            for m in MODALITIES:
                sig = batch.signals.get(m)
                if sig is not None:
                    clean[m] = sig.clone()
                    batch.signals[m] = self._augmenter.apply(m, sig)
            batch.metadata["clean_signals"] = clean
        return batch
