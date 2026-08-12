
from __future__ import annotations

import torch
import torch.nn.functional as F


def nt_xent(z_a: torch.Tensor, z_b: torch.Tensor, temperature: float = 0.1) -> torch.Tensor:
    """SimCLR NT-Xent: symmetric InfoNCE with fixed temperature (positive = same row)."""
    za = F.normalize(z_a.float(), dim=-1)
    zb = F.normalize(z_b.float(), dim=-1)
    logits = (za @ zb.t()) / temperature               # (B, B)
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))


def byol_loss(pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    """BYOL normalized-MSE (2 - 2 cos) of online prediction vs stop-grad target."""
    p = F.normalize(pred.float(), dim=-1)
    t = F.normalize(target.float().detach(), dim=-1)
    return (2.0 - 2.0 * (p * t).sum(dim=-1)).mean()


def barlow_twins_loss(z_a: torch.Tensor, z_b: torch.Tensor, lambda_: float = 0.005) -> torch.Tensor:
    """Barlow Twins: batch-standardized cross-correlation pushed to the identity."""
    za = z_a.float()
    zb = z_b.float()
    b = za.shape[0]
    za = (za - za.mean(0)) / (za.std(0) + 1e-5)
    zb = (zb - zb.mean(0)) / (zb.std(0) + 1e-5)
    c = (za.t() @ zb) / b                               # (D, D) cross-correlation
    on_diag = (torch.diagonal(c) - 1.0).pow(2).sum()
    off_diag = c.pow(2).sum() - torch.diagonal(c).pow(2).sum()
    return (on_diag + lambda_ * off_diag) / c.shape[0]  # /D -> O(1), comparable to other intra objectives
