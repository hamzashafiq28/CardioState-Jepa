
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn


class CanonicalAggregator(nn.Module):
    def __init__(self, shared_dim: int = 256, mode: str = "quality_weighted", num_heads: int = 4):
        super().__init__()
        if mode not in ("quality_weighted", "learned_query"):
            raise ValueError(f"unknown aggregator mode {mode!r}")
        self.mode = mode
        self.shared_dim = shared_dim
        if mode == "learned_query":
            self.query = nn.Parameter(torch.zeros(1, 1, shared_dim))
            nn.init.trunc_normal_(self.query, std=0.02)
            self.attn = nn.MultiheadAttention(shared_dim, num_heads, batch_first=True)

    def forward(
        self,
        shared_aligned: Dict[str, torch.Tensor],
        weights: Optional[Dict[str, torch.Tensor]] = None,
        available: Optional[Dict[str, torch.Tensor]] = None,
    ) -> Tuple[torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        mods: List[str] = list(shared_aligned.keys())
        if not mods:
            raise ValueError("aggregator received no modalities")
        ref = shared_aligned[mods[0]]
        b, n, d = ref.shape
        device = ref.device
        eps = 1e-6

        w_stack = []
        for m in mods:
            w = weights[m] if weights and m in weights else torch.ones(b, n, device=device)
            if available is not None and m in available:
                w = w * available[m].to(w.dtype)[:, None]
            w_stack.append(w.clamp_min(0.0))
        w_stack = torch.stack(w_stack, dim=0)
        z_stack = torch.stack([shared_aligned[m] for m in mods], dim=0)

        denom = w_stack.sum(dim=0).clamp_min(eps)
        canonical = (w_stack.unsqueeze(-1) * z_stack).sum(dim=0) / denom.unsqueeze(-1)

        fusion_weights = {m: (w_stack[i] / denom) for i, m in enumerate(mods)}

        if self.mode == "learned_query":
            q = self.query.expand(b, -1, -1)
            pooled, _ = self.attn(q, canonical, canonical, need_weights=False)
            pooled = pooled.squeeze(1)
        else:
            pooled = canonical.mean(dim=1)
        return canonical, pooled, fusion_weights
