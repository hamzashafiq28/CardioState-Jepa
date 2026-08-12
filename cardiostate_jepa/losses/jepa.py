
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def _norm(x: torch.Tensor) -> torch.Tensor:
    return F.layer_norm(x, (x.shape[-1],))


def _masked_huber(pred: torch.Tensor, target: torch.Tensor, mask: torch.Tensor, beta: float) -> torch.Tensor:
    if mask.sum() == 0:
        return pred.new_zeros(())
    p = _norm(pred)[mask]
    t = _norm(target.detach())[mask]
    return F.smooth_l1_loss(p, t, beta=beta)


class IntraModalJEPALoss(nn.Module):

    def __init__(self, lambda_private: float = 0.5, beta: float = 1.0):
        super().__init__()
        self.lambda_private = lambda_private
        self.beta = beta

    def forward(
        self,
        pred_shared: torch.Tensor,
        target_shared: torch.Tensor,
        mask: torch.Tensor,
        pred_private: Optional[torch.Tensor] = None,
        target_private: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        shared = _masked_huber(pred_shared, target_shared, mask, self.beta)
        out = {"intra_shared": shared, "valid_tokens": mask.sum().detach()}
        total = shared
        if pred_private is not None and target_private is not None:
            priv = _masked_huber(pred_private, target_private, mask, self.beta)
            out["intra_private"] = priv
            total = total + self.lambda_private * priv
        out["intra"] = total
        return out


class CrossModalJEPALoss(nn.Module):

    def __init__(self, beta: float = 1.0):
        super().__init__()
        self.beta = beta

    def forward(
        self,
        pred_shared: torch.Tensor,
        aligned_target: torch.Tensor,
        mask: torch.Tensor,
        confidence: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        if mask.sum() == 0:
            z = pred_shared.new_zeros(())
            return {"cross": z, "cross_valid": mask.sum().detach()}
        p = _norm(pred_shared)
        t = _norm(aligned_target.detach())
        per = F.smooth_l1_loss(p, t, beta=self.beta, reduction="none").mean(-1)
        w = mask.float()
        if confidence is not None:
            w = w * confidence.clamp(0, 1)
        denom = w.sum().clamp_min(1e-6)
        loss = (per * w).sum() / denom
        return {"cross": loss, "cross_valid": mask.sum().detach()}
