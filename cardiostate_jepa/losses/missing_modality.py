
from __future__ import annotations

from typing import Dict, List

import torch
import torch.nn as nn


class MissingModalityLoss(nn.Module):
    def forward(self, c_all: torch.Tensor, c_subsets: List[torch.Tensor]) -> Dict[str, torch.Tensor]:
        if not c_subsets:
            return {"missing_modality": c_all.new_zeros(()), "missing_subsets": torch.tensor(0)}
        target = c_all.detach()
        loss = c_all.new_zeros(())
        for c_s in c_subsets:
            loss = loss + (c_s - target).pow(2).mean()
        loss = loss / len(c_subsets)
        return {"missing_modality": loss, "missing_subsets": torch.tensor(len(c_subsets))}
