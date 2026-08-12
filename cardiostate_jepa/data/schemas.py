
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

import torch

MODALITIES: Tuple[str, ...] = ("ecg", "ppg", "pcg")


def _check_modality(name: str) -> None:
    if name not in MODALITIES:
        raise KeyError(f"unknown modality {name!r}; expected one of {MODALITIES}")


@dataclass
class MaskConfig:

    ratio_range: Tuple[float, float] = (0.45, 0.75)
    block_mixture: Tuple[float, float, float, float] = (0.35, 0.30, 0.20, 0.15)
    min_block: int = 4
    seed: Optional[int] = None
    allow_modality_dropout: bool = True
    random_only: bool = False


@dataclass
class MultimodalBatch:

    signals: Dict[str, Optional[torch.Tensor]]
    available: Dict[str, torch.Tensor]
    sampling_rates: Dict[str, float]
    timestamps: Dict[str, Optional[torch.Tensor]] = field(default_factory=dict)
    quality: Dict[str, Optional[torch.Tensor]] = field(default_factory=dict)
    subject_id: List[str] = field(default_factory=list)
    record_id: List[str] = field(default_factory=list)
    dataset_id: List[str] = field(default_factory=list)
    sample_id: List[str] = field(default_factory=list)
    labels: Dict[str, torch.Tensor] = field(default_factory=dict)
    anchors: Dict[str, List] = field(default_factory=dict)
    metadata: Dict = field(default_factory=dict)

    def __post_init__(self) -> None:
        for m in MODALITIES:
            self.signals.setdefault(m, None)
            if m not in self.available:
                self.available[m] = torch.zeros(self.batch_size, dtype=torch.bool)
            self.sampling_rates.setdefault(m, 0.0)
            self.timestamps.setdefault(m, None)
            self.quality.setdefault(m, None)
        self._validate()

    def _validate(self) -> None:
        b = self.batch_size
        for m in MODALITIES:
            sig = self.signals[m]
            avail = self.available[m]
            if avail.shape[0] != b:
                raise ValueError(
                    f"available[{m!r}] has batch {avail.shape[0]} != {b}"
                )
            if sig is not None:
                if sig.dim() != 3:
                    raise ValueError(
                        f"signals[{m!r}] must be (B,C,T); got {tuple(sig.shape)}"
                    )
                if sig.shape[0] != b:
                    raise ValueError(
                        f"signals[{m!r}] batch {sig.shape[0]} != {b}"
                    )
                ts = self.timestamps.get(m)
                if ts is not None and ts.shape[-1] != sig.shape[-1]:
                    raise ValueError(
                        f"timestamps[{m!r}] length {ts.shape[-1]} != "
                        f"signal length {sig.shape[-1]}"
                    )

    @property
    def batch_size(self) -> int:
        for m in MODALITIES:
            sig = self.signals.get(m)
            if sig is not None:
                return sig.shape[0]
            avail = self.available.get(m)
            if avail is not None and avail.numel() > 0:
                return avail.shape[0]
        return 0

    def present_modalities(self) -> List[str]:
        return [m for m in MODALITIES if bool(self.available[m].any())]

    def is_paired(self) -> bool:
        stacked = torch.stack([self.available[m] for m in MODALITIES], dim=0)
        return bool((stacked.sum(dim=0) >= 2).any())

    def to(self, device: torch.device | str) -> "MultimodalBatch":
        def _move(x):
            return x.to(device) if isinstance(x, torch.Tensor) else x

        self.signals = {k: _move(v) for k, v in self.signals.items()}
        self.available = {k: _move(v) for k, v in self.available.items()}
        self.timestamps = {k: _move(v) for k, v in self.timestamps.items()}
        self.quality = {k: _move(v) for k, v in self.quality.items()}
        self.labels = {k: _move(v) for k, v in self.labels.items()}
        return self

    def label(self, key: str) -> Optional[torch.Tensor]:
        return self.labels.get(key)

    def pin_memory(self) -> "MultimodalBatch":
        def _pin(x):
            return x.pin_memory() if isinstance(x, torch.Tensor) else x

        self.signals = {k: _pin(v) for k, v in self.signals.items()}
        self.available = {k: _pin(v) for k, v in self.available.items()}
        self.timestamps = {k: _pin(v) for k, v in self.timestamps.items()}
        self.quality = {k: _pin(v) for k, v in self.quality.items()}
        self.labels = {k: _pin(v) for k, v in self.labels.items()}
        return self


@dataclass
class CardioStateOutput:

    loss: Optional[torch.Tensor]
    losses: Dict[str, torch.Tensor]
    shared_tokens: Dict[str, torch.Tensor]
    private_tokens: Dict[str, torch.Tensor]
    target_shared_tokens: Dict[str, torch.Tensor]
    target_private_tokens: Dict[str, torch.Tensor]
    canonical_tokens: Optional[torch.Tensor]
    canonical_pooled: Optional[torch.Tensor]
    delay_estimates: Dict[Tuple[str, str], torch.Tensor]
    alignment_matrices: Optional[Dict[Tuple[str, str], torch.Tensor]]
    masks: Dict[str, torch.Tensor]
    diagnostics: Dict[str, torch.Tensor]
    encoder_tokens: Optional[Dict[str, torch.Tensor]] = None
