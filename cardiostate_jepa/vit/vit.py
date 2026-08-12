
import math
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F


def get_1d_pos_embed(dim: int, num_patches: int) -> torch.Tensor:
    assert dim % 2 == 0
    position = torch.arange(num_patches).unsqueeze(1).float()
    div_term = torch.exp(
        torch.arange(0, dim, 2).float() * (-math.log(10000.0) / dim)
    )
    pe = torch.zeros(1, num_patches, dim)
    pe[0, :, 0::2] = torch.sin(position * div_term)
    pe[0, :, 1::2] = torch.cos(position * div_term)
    return pe


def apply_mask(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    mask = mask.unsqueeze(-1).expand(-1, -1, x.size(-1))
    return torch.gather(x, dim=1, index=mask)


class PatchEmbedding(nn.Module):

    def __init__(self, dim: int, in_channels: int, patch_size: int, bias: bool = True):
        super().__init__()
        self.proj = nn.Conv1d(
            in_channels, dim,
            kernel_size=patch_size, stride=patch_size, bias=bias,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).transpose(1, 2)


class MLP(nn.Module):
    def __init__(self, in_features: int, hidden_features: int,
                 dropout: float = 0.0, bias: bool = True):
        super().__init__()
        self.fc1 = nn.Linear(in_features, hidden_features, bias=bias)
        self.act = nn.GELU()
        self.drop1 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()
        self.fc2 = nn.Linear(hidden_features, in_features, bias=bias)
        self.drop2 = nn.Dropout(dropout) if dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.drop2(self.fc2(self.drop1(self.act(self.fc1(x)))))


class Attention(nn.Module):

    def __init__(
        self,
        dim: int,
        num_heads: int,
        qkv_bias: bool = False,
        bias: bool = True,
        attn_dropout: float = 0.0,
        proj_dropout: float = 0.0,
    ):
        super().__init__()
        assert dim % num_heads == 0
        self.num_heads = num_heads
        self.head_dim = dim // num_heads
        self.scale = self.head_dim ** -0.5
        self.qkv = nn.Linear(dim, dim * 3, bias=qkv_bias)
        self.attn_dropout = attn_dropout
        self.proj = nn.Linear(dim, dim, bias=bias)
        self.proj_dropout = nn.Dropout(proj_dropout) if proj_dropout > 0 else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, N, C = x.shape
        qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        q, k, v = qkv[0], qkv[1], qkv[2]
        dropout_p = self.attn_dropout if self.training else 0.0
        out = F.scaled_dot_product_attention(q, k, v, dropout_p=dropout_p)
        out = out.transpose(1, 2).reshape(B, N, C)
        return self.proj_dropout(self.proj(out))


class LayerScale(nn.Module):
    def __init__(self, dim: int, eps: float = 0.1):
        super().__init__()
        self.weight = nn.Parameter(eps * torch.ones(dim))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x * self.weight


class Block(nn.Module):
    def __init__(
        self,
        dim: int,
        num_heads: int,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        bias: bool = True,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        eps: float = 1e-6,
        layer_scale_eps: float = 0.0,
    ):
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=eps, bias=bias)
        self.attn = Attention(
            dim, num_heads=num_heads, qkv_bias=qkv_bias, bias=bias,
            attn_dropout=attn_dropout, proj_dropout=dropout,
        )
        self.attn_ls = LayerScale(dim, layer_scale_eps) if layer_scale_eps else nn.Identity()
        self.norm2 = nn.LayerNorm(dim, eps=eps, bias=bias)
        self.mlp = MLP(dim, int(dim * mlp_ratio), dropout=dropout, bias=bias)
        self.mlp_ls = LayerScale(dim, layer_scale_eps) if layer_scale_eps else nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn_ls(self.attn(self.norm1(x)))
        x = x + self.mlp_ls(self.mlp(self.norm2(x)))
        return x


class VisionTransformer(nn.Module):

    def __init__(
        self,
        channel_size: int = 5000,
        patch_size: int = 25,
        num_channels: int = 12,
        dim: int = 384,
        depth: int = 8,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        qkv_bias: bool = False,
        bias: bool = False,
        dropout: float = 0.0,
        attn_dropout: float = 0.0,
        num_registers: int = 1,
        norm_eps: float = 1e-6,
        layer_scale_eps: float = 0.0,
        keep_registers: bool = False,
        external_tokenizer: bool = False,
        num_patches_override: Optional[int] = None,
    ):
        super().__init__()
        if external_tokenizer:
            assert num_patches_override is not None, (
                "external_tokenizer=True requires num_patches_override"
            )
            num_patches = int(num_patches_override)
            self.patch_embed = None
        else:
            assert channel_size % patch_size == 0
            num_patches = channel_size // patch_size
            self.patch_embed = PatchEmbedding(dim, num_channels, patch_size, bias=bias)

        self.external_tokenizer = external_tokenizer
        self.channel_size = channel_size
        self.patch_size = patch_size
        self.num_channels = num_channels
        self.dim = dim
        self.depth = depth
        self.num_patches = num_patches
        self.num_registers = num_registers
        self.keep_registers = keep_registers

        self.register_buffer(
            "pos_embed", get_1d_pos_embed(dim, num_patches), persistent=False
        )
        if num_registers > 0:
            self.registers = nn.Parameter(torch.empty(1, num_registers, dim))
            nn.init.trunc_normal_(self.registers, mean=0.0, std=0.02)

        self.blocks = nn.ModuleList([
            Block(
                dim=dim, num_heads=num_heads, mlp_ratio=mlp_ratio,
                qkv_bias=qkv_bias, bias=bias, dropout=dropout,
                attn_dropout=attn_dropout, eps=norm_eps,
                layer_scale_eps=layer_scale_eps,
            )
            for _ in range(depth)
        ])
        self.norm = nn.LayerNorm(dim, eps=norm_eps, bias=bias)

        self._init_weights()

    def _init_weights(self):
        for name, module in self.named_modules():
            if isinstance(module, (nn.Linear, nn.Conv1d)):
                if name.endswith("mlp.fc2") or name.endswith("attn.proj"):
                    std = 0.02 / math.sqrt(2 * self.depth)
                else:
                    std = 0.02
                nn.init.trunc_normal_(module.weight, mean=0.0, std=std)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)
            elif isinstance(module, nn.LayerNorm):
                nn.init.ones_(module.weight)
                if module.bias is not None:
                    nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> torch.Tensor:
        if self.patch_embed is not None:
            x = self.patch_embed(x)
        B, N, D = x.size()
        x = x + self.pos_embed[:, :N]
        if mask is not None:
            x = apply_mask(x, mask)
        if self.num_registers > 0:
            registers = self.registers.expand(B, -1, -1)
            x = torch.cat([registers, x], dim=1)
        for block in self.blocks:
            x = block(x)
        x = self.norm(x)
        if not self.keep_registers and self.num_registers > 0:
            x = x[:, self.num_registers:]
        return x
