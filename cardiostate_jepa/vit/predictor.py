
import math
from typing import Optional

import torch
import torch.nn as nn

from .vit import Block, apply_mask, get_1d_pos_embed


class Predictor(nn.Module):
    def __init__(
        self,
        channel_size: int = 5000,
        patch_size: int = 25,
        dim: int = 384,
        encoder_depth: int = 8,
        pred_dim: int = 192,
        pred_depth: int = 8,
        pred_num_heads: int = 6,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        bias: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        norm_eps: float = 1e-6,
        num_patches_override: Optional[int] = None,
    ):
        super().__init__()
        if num_patches_override is not None:
            num_patches = int(num_patches_override)
        else:
            assert channel_size % patch_size == 0
            num_patches = channel_size // patch_size

        self.embed = nn.Linear(dim, pred_dim, bias=bias)
        self.mask_token = nn.Parameter(torch.zeros(1, 1, pred_dim))
        self.register_buffer(
            "pos_embed", get_1d_pos_embed(pred_dim, num_patches), persistent=False
        )

        self.blocks = nn.ModuleList([
            Block(
                dim=pred_dim, num_heads=pred_num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, bias=bias, dropout=dropout,
                attn_dropout=attn_dropout, eps=norm_eps,
            )
            for _ in range(pred_depth)
        ])
        self.norm = nn.LayerNorm(pred_dim, eps=norm_eps, bias=bias)
        self.proj = nn.Linear(pred_dim, dim, bias=bias)
        self.encoder_depth = encoder_depth

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, nn.Linear):
                if name.endswith("mlp.fc2") or name.endswith("attn.proj"):
                    std = 0.02 / math.sqrt(2 * self.encoder_depth)
                else:
                    std = 0.02
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
        nn.init.trunc_normal_(self.mask_token, mean=0.0, std=0.02)

    def forward(
        self,
        x: torch.Tensor,
        mask_encoder: torch.Tensor,
        mask_predictor: torch.Tensor,
    ) -> torch.Tensor:
        B, K = mask_predictor.size()
        pos_embed = self.pos_embed.expand(B, -1, -1)
        pos_encoder = apply_mask(pos_embed, mask_encoder)
        pos_predictor = apply_mask(pos_embed, mask_predictor)

        x = self.embed(x) + pos_encoder
        mask_token = self.mask_token.expand(B, K, -1) + pos_predictor
        x = torch.cat([x, mask_token], dim=1)

        for block in self.blocks:
            x = block(x)
        x = self.norm(x)

        out = x[:, -K:]
        return self.proj(out)
