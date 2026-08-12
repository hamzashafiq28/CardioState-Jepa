
from __future__ import annotations

from typing import Dict

import torch
import torch.nn as nn

from ..data.schemas import MODALITIES


def _mlp(in_dim: int, out_dim: int, depth: int, hidden: int) -> nn.Sequential:
    if depth <= 1:
        return nn.Sequential(nn.Linear(in_dim, out_dim))
    layers = [nn.Linear(in_dim, hidden), nn.GELU()]
    for _ in range(depth - 2):
        layers += [nn.Linear(hidden, hidden), nn.GELU()]
    layers += [nn.Linear(hidden, out_dim)]
    return nn.Sequential(*layers)


class SharedPrivateProjector(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        shared_dim: int = 256,
        private_dim: int = 128,
        depth: int = 2,
        hidden: int = 384,
        normalize: bool = True,
    ):
        super().__init__()
        self.shared_dim = shared_dim
        self.private_dim = private_dim
        self.shared = _mlp(d_model, shared_dim, depth, hidden)
        self.private = nn.ModuleDict(
            {m: _mlp(d_model, private_dim, depth, hidden) for m in MODALITIES}
        )
        self.normalize = normalize
        if normalize:
            self.shared_norm = nn.LayerNorm(shared_dim)
            self.private_norm = nn.ModuleDict(
                {m: nn.LayerNorm(private_dim) for m in MODALITIES}
            )

    def project_shared(self, tokens: torch.Tensor) -> torch.Tensor:
        z = self.shared(tokens)
        return self.shared_norm(z) if self.normalize else z

    def project_private(self, tokens: torch.Tensor, modality: str) -> torch.Tensor:
        z = self.private[modality](tokens)
        return self.private_norm[modality](z) if self.normalize else z

    def forward(
        self, tokens_by_modality: Dict[str, torch.Tensor]
    ) -> Dict[str, Dict[str, torch.Tensor]]:
        shared, private = {}, {}
        for m, h in tokens_by_modality.items():
            shared[m] = self.project_shared(h)
            private[m] = self.project_private(h, m)
        return {"shared": shared, "private": private}
