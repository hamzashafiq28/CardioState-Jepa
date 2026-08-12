
from __future__ import annotations

from typing import Dict, Optional

import torch
import torch.nn as nn

from ..data.schemas import MODALITIES
from .transformer import TransformerEncoder


class Predictor(nn.Module):
    def __init__(
        self,
        d_model: int = 384,
        depth: int = 4,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        shared_dim: int = 256,
        private_dim: int = 128,
        use_delay_embed: bool = True,
        predictor_dim: Optional[int] = None,
    ):
        super().__init__()
        pd = int(predictor_dim) if predictor_dim else d_model
        self.input_proj = nn.Linear(d_model, pd) if pd != d_model else nn.Identity()
        self.refiner = TransformerEncoder(
            dim=pd, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio, bias=True
        )
        self.shared_head = nn.Sequential(
            nn.Linear(pd, pd), nn.GELU(), nn.Linear(pd, shared_dim)
        )
        self.private_head = nn.ModuleDict(
            {
                m: nn.Sequential(
                    nn.Linear(pd, pd), nn.GELU(), nn.Linear(pd, private_dim)
                )
                for m in MODALITIES
            }
        )
        self.use_delay_embed = use_delay_embed
        if use_delay_embed:
            self.delay_proj = nn.Linear(1, pd)

    def forward(
        self,
        context: torch.Tensor,
        modality: str,
        *,
        key_padding_mask: Optional[torch.Tensor] = None,
        delay: Optional[torch.Tensor] = None,
        predict_private: bool = True,
    ) -> Dict[str, torch.Tensor]:
        x = self.input_proj(context)
        if self.use_delay_embed and delay is not None:
            x = x + self.delay_proj(delay.unsqueeze(-1))
        x = self.refiner(x, key_padding_mask)
        out = {"shared": self.shared_head(x)}
        if predict_private:
            out["private"] = self.private_head[modality](x)
        return out
