"""InfoNCE contrastive intra objective (non-predictive SSL baseline)."""
from __future__ import annotations

import torch
import torch.nn.functional as F


def info_nce(z_a: torch.Tensor, z_b: torch.Tensor, logit_scale: torch.Tensor) -> torch.Tensor:
    """Symmetric InfoNCE between paired views z_a, z_b (positive = same row).

    z_a, z_b : (B, D) projected embeddings. logit_scale : learnable scalar (log space).
    """
    za = F.normalize(z_a.float(), dim=-1)
    zb = F.normalize(z_b.float(), dim=-1)
    scale = logit_scale.exp().clamp(max=100.0)
    logits = scale * za @ zb.t()                       # (B, B)
    labels = torch.arange(z_a.shape[0], device=z_a.device)
    return 0.5 * (F.cross_entropy(logits, labels) + F.cross_entropy(logits.t(), labels))
