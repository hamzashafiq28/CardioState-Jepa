
from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class VICRegLoss(nn.Module):

    def __init__(
        self,
        sim_w: float = 25.0,
        std_w: float = 25.0,
        cov_w: float = 1.0,
        gamma: float = 1.0,
        eps: float = 1e-4,
    ):
        super().__init__()
        self.sim_w = sim_w
        self.std_w = std_w
        self.cov_w = cov_w
        self.gamma = gamma
        self.eps = eps

    def forward(self, z_a: torch.Tensor, z_b: torch.Tensor):
        z_a = z_a.float()
        z_b = z_b.float()

        B, D = z_a.shape
        if z_b.shape != z_a.shape:
            raise ValueError(
                f"VICReg expects matching shapes, got {z_a.shape} vs {z_b.shape}"
            )

        sim = F.mse_loss(z_a, z_b)

        std_a = torch.sqrt(z_a.var(dim=0) + self.eps)
        std_b = torch.sqrt(z_b.var(dim=0) + self.eps)
        std = (
            torch.mean(F.relu(self.gamma - std_a))
            + torch.mean(F.relu(self.gamma - std_b))
        )

        z_a_c = z_a - z_a.mean(dim=0)
        z_b_c = z_b - z_b.mean(dim=0)
        denom = max(B - 1, 1)
        cov_a = (z_a_c.T @ z_a_c) / denom
        cov_b = (z_b_c.T @ z_b_c) / denom
        eye = torch.eye(D, device=cov_a.device, dtype=cov_a.dtype)
        cov_a_off = cov_a - cov_a * eye
        cov_b_off = cov_b - cov_b * eye
        cov = (cov_a_off.pow(2).sum() + cov_b_off.pow(2).sum()) / D

        total = self.sim_w * sim + self.std_w * std + self.cov_w * cov
        return total, {
            "vicreg_inv": sim.detach(),
            "vicreg_var": std.detach(),
            "vicreg_cov": cov.detach(),
        }
