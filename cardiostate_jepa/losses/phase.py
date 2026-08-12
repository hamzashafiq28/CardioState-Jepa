
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn


class PhaseLoss(nn.Module):
    def __init__(self) -> None:
        super().__init__()

    def forward(
        self,
        sincos_pred: torch.Tensor,
        phase_target: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        sin_t = torch.sin(phase_target)
        cos_t = torch.cos(phase_target)
        cos_diff = sincos_pred[..., 0] * sin_t + sincos_pred[..., 1] * cos_t
        per = 1.0 - cos_diff
        if confidence is None:
            confidence = torch.ones_like(per)
        denom = confidence.sum().clamp_min(1e-6)
        loss = (per * confidence).sum() / denom
        return {"phase": loss, "phase_coverage": (confidence > 0).float().mean().detach()}


def aligned_phase_consistency(
    phase_m: torch.Tensor,
    phase_n_aligned: torch.Tensor,
    confidence: Optional[torch.Tensor] = None,
) -> torch.Tensor:
    per = 1.0 - torch.cos(phase_m - phase_n_aligned)
    if confidence is None:
        return per.mean()
    return (per * confidence).sum() / confidence.sum().clamp_min(1e-6)
