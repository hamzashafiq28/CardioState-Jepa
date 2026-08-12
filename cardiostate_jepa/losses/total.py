
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, Optional, Tuple

import torch

_DEFAULT_WEIGHTS = {
    "intra": 1.0,
    "cross": 1.0,
    "state": 0.05,
    "orth": 0.02,
    "delay": 0.10,
    "phase": 0.10,
    "beat": 0.10,
    "interval": 0.05,
    "missing_modality": 0.50,
    "private_modality": 0.05,
    "shared_adversarial": 0.01,
    "vc_std": 0.1,
    "vc_cov": 0.01,
}

_DEFAULT_START = {
    "intra": 0,
    "cross": 0,
    "state": 0,
    "orth": 0,
    "delay": 0,
    "phase": 0,
    "beat": 0,
    "interval": 0,
    "missing_modality": 0,
    "private_modality": 0,
    "shared_adversarial": 0,
}


@dataclass
class LossWeights:
    weights: Dict[str, float] = field(default_factory=lambda: dict(_DEFAULT_WEIGHTS))
    start_step: Dict[str, int] = field(default_factory=lambda: dict(_DEFAULT_START))
    ramp_steps: int = 0

    @classmethod
    def from_config(cls, cfg: Optional[dict]) -> "LossWeights":
        weights = dict(_DEFAULT_WEIGHTS)
        start = dict(_DEFAULT_START)
        ramp = 0
        if cfg:
            for k, v in (cfg.get("weights") or {}).items():
                weights[k] = float(v)
            for k, v in (cfg.get("start_step") or {}).items():
                start[k] = int(v)
            ramp = int(cfg.get("ramp_steps", 0))
        return cls(weights=weights, start_step=start, ramp_steps=ramp)

    def scheduled(self, name: str, step: int) -> float:
        w = self.weights.get(name, 0.0)
        s = self.start_step.get(name, 0)
        if step < s:
            return 0.0
        if self.ramp_steps > 0:
            return w * min(1.0, (step - s) / self.ramp_steps)
        return w


class TotalLoss:

    def __init__(self, weights: Optional[LossWeights] = None):
        self.weights = weights or LossWeights()

    def __call__(
        self,
        raw: Dict[str, torch.Tensor],
        step: int = 0,
        counts: Optional[Dict[str, torch.Tensor]] = None,
        skipped: Optional[Dict[str, str]] = None,
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        device = next((v.device for v in raw.values() if isinstance(v, torch.Tensor)), torch.device("cpu"))
        total = torch.zeros((), device=device)
        logs: Dict[str, float] = {}
        for name, value in raw.items():
            w = self.weights.scheduled(name, step)
            weighted = w * value
            total = total + weighted
            logs[f"raw/{name}"] = float(value.detach())
            logs[f"weight/{name}"] = float(w)
            logs[f"weighted/{name}"] = float(weighted.detach())
        if counts:
            for name, c in counts.items():
                logs[f"count/{name}"] = float(c)
        if skipped:
            for name, reason in skipped.items():
                logs[f"skipped/{name}"] = 1.0
        logs["total"] = float(total.detach())
        return total, logs
