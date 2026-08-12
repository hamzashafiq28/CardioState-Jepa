
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def orthogonality(z_shared: torch.Tensor, z_private: torch.Tensor) -> torch.Tensor:
    if z_shared.shape[0] < 2:
        return z_shared.new_zeros(())
    zs = z_shared - z_shared.mean(0, keepdim=True)
    zp = z_private - z_private.mean(0, keepdim=True)
    n = zs.shape[0]
    cross = (zs.T @ zp) / n
    return cross.pow(2).sum()


class SharedPrivateSeparationLoss(nn.Module):
    def __init__(
        self,
        orth_weight: float = 1.0,
        private_mod_weight: float = 1.0,
        shared_adv_weight: float = 0.0,
    ):
        super().__init__()
        self.orth_weight = orth_weight
        self.private_mod_weight = private_mod_weight
        self.shared_adv_weight = shared_adv_weight

    def forward(
        self,
        z_shared: torch.Tensor,
        z_private: torch.Tensor,
        private_mod_logits: Optional[torch.Tensor] = None,
        shared_adv_logits: Optional[torch.Tensor] = None,
        modality_labels: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        out: Dict[str, torch.Tensor] = {}
        orth = orthogonality(z_shared, z_private)
        out["orth"] = self.orth_weight * orth
        total = out["orth"]
        if private_mod_logits is not None and modality_labels is not None:
            ce = F.cross_entropy(private_mod_logits, modality_labels)
            out["private_modality"] = self.private_mod_weight * ce
            total = total + out["private_modality"]
        if (
            self.shared_adv_weight > 0
            and shared_adv_logits is not None
            and modality_labels is not None
        ):
            adv = F.cross_entropy(shared_adv_logits, modality_labels)
            out["shared_adversarial"] = self.shared_adv_weight * adv
            total = total + out["shared_adversarial"]
        out["shared_private"] = total
        return out
