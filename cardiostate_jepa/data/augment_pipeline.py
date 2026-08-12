
from __future__ import annotations

from typing import Dict, Optional

import torch

from ..perturbations import (
    AugmentationPipeline,
    BaselineShift,
    BaselineWander,
    EMGNoise,
    PowerlineNoise,
    RandomLeadsMask,
)


def build_ecg_pipeline(fs: int, p: Optional[dict] = None) -> AugmentationPipeline:
    p = p or {}
    amp = float(p.get("max_amplitude", 0.3))
    return AugmentationPipeline([
        PowerlineNoise(max_amplitude=amp, p=float(p.get("powerline_prob", 0.3)), freq=fs, dependency=True),
        EMGNoise(max_amplitude=amp, p=float(p.get("emg_prob", 0.3)), dependency=True),
        BaselineShift(max_amplitude=amp, p=float(p.get("baseline_shift_prob", 0.2)), freq=fs, dependency=False),
        BaselineWander(max_amplitude=amp, p=float(p.get("baseline_wander_prob", 0.3)), freq=fs, dependency=True),
    ])


def build_ecg_lead_mask(p: Optional[dict] = None) -> RandomLeadsMask:
    p = p or {}
    return RandomLeadsMask(p=float(p.get("lead_mask_prob", 0.5)),
                           mask_leads_selection="random",
                           mask_leads_prob=float(p.get("lead_drop_prob", 0.4)))


def build_ppg_pipeline(fs: int, p: Optional[dict] = None) -> AugmentationPipeline:
    p = p or {}
    amp = float(p.get("max_amplitude", 0.3))
    return AugmentationPipeline([
        PowerlineNoise(max_amplitude=amp, p=float(p.get("powerline_prob", 0.3)), freq=fs, dependency=False),
        EMGNoise(max_amplitude=amp, p=float(p.get("emg_prob", 0.3)), dependency=False),
        BaselineShift(max_amplitude=amp, p=float(p.get("baseline_shift_prob", 0.2)), freq=fs, dependency=False),
        BaselineWander(max_amplitude=amp, p=float(p.get("baseline_wander_prob", 0.3)), freq=fs, dependency=False),
    ])


def build_pcg_pipeline(fs: int, p: Optional[dict] = None) -> AugmentationPipeline:
    p = p or {}
    return AugmentationPipeline([
        EMGNoise(max_amplitude=float(p.get("noise_amplitude", 0.05)), p=float(p.get("noise_prob", 0.3)), dependency=False),
        BaselineWander(max_amplitude=float(p.get("wander_amplitude", 0.05)), p=float(p.get("wander_prob", 0.2)), freq=fs, dependency=False),
    ])


_BUILDERS = {"ecg": build_ecg_pipeline, "ppg": build_ppg_pipeline, "pcg": build_pcg_pipeline}


class ModalityAugmenter:

    def __init__(self, fs_map: Dict[str, float], cfg: Optional[dict] = None):
        cfg = cfg or {}
        self.pipelines = {}
        ecg_fs = int(fs_map.get("ecg", 0)) or 500
        for m, builder in _BUILDERS.items():
            fs = int(fs_map.get(m, 0)) or 500
            self.pipelines[m] = builder(fs, cfg.get(m))
        self.ecg_lead_mask = build_ecg_lead_mask(cfg.get("ecg"))
        self.ecg_single = build_ppg_pipeline(ecg_fs, cfg.get("ecg"))

    def apply(self, modality: str, signal: torch.Tensor) -> torch.Tensor:
        if modality == "ecg":
            return self._apply_ecg(signal)
        pipe = self.pipelines.get(modality)
        if pipe is None:
            return signal
        return torch.stack([pipe(signal[b]) for b in range(signal.shape[0])], dim=0)

    def _apply_ecg(self, signal: torch.Tensor) -> torch.Tensor:
        out = []
        for b in range(signal.shape[0]):
            x = signal[b]
            n_real = int((x.abs().sum(dim=-1) > 1e-8).sum().item())
            if n_real > 1:
                x = self.pipelines["ecg"](x)
                x = self.ecg_lead_mask(x)
            else:
                x = self.ecg_single(x)
            out.append(x)
        return torch.stack(out, dim=0)
