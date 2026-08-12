"""Raw-signal masked reconstruction (MAE-style, non-latent) intra objective."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def masked_recon_loss(pred: torch.Tensor, target: torch.Tensor, masked: torch.Tensor) -> torch.Tensor:
    """MSE on masked patches only.

    pred, target : (B, N, C*patch) raw patch values (predicted vs true).
    masked       : (B, N) bool, already ANDed with availability.
    """
    m = masked.unsqueeze(-1).to(pred.dtype)
    denom = m.sum().clamp_min(1.0)
    return (F.mse_loss(pred, target, reduction="none") * m).sum() / denom
