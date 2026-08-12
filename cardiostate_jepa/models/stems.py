
from __future__ import annotations

from typing import Dict, Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..data.schemas import MODALITIES
from ..vit.vit import get_1d_pos_embed

_DEFAULT_CHANNELS = {"ecg": 12, "ppg": 1, "pcg": 1}


class _DepthwiseMultiScale(nn.Module):

    def __init__(self, dim: int, kernels: Tuple[int, ...] = (3, 5, 7)):
        super().__init__()
        self.branches = nn.ModuleList(
            [nn.Conv1d(dim, dim, k, padding=k // 2, groups=dim) for k in kernels]
        )
        self.point = nn.Conv1d(dim * len(kernels), dim, 1)
        self.norm = nn.GroupNorm(1, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        feats = torch.cat([b(x) for b in self.branches], dim=1)
        return x + self.norm(self.point(feats))


class ModalityStem(nn.Module):

    def __init__(
        self,
        modality: str,
        d_model: int,
        patch_size: int,
        in_channels: Optional[int] = None,
        hidden: Optional[int] = None,
    ):
        super().__init__()
        if modality not in MODALITIES:
            raise ValueError(f"unknown modality {modality!r}")
        self.modality = modality
        self.patch_size = int(patch_size)
        self.in_channels = int(in_channels or _DEFAULT_CHANNELS[modality])
        hidden = hidden or d_model
        self.proj = nn.Conv1d(
            self.in_channels, hidden, kernel_size=self.patch_size, stride=self.patch_size
        )
        self.gn = nn.GroupNorm(1, hidden)
        self.ms = _DepthwiseMultiScale(hidden)
        self.out = nn.Linear(hidden, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() != 3:
            raise ValueError(f"{self.modality} stem expects (B,C,T); got {tuple(x.shape)}")
        if x.shape[1] != self.in_channels:
            raise ValueError(
                f"{self.modality} stem expects {self.in_channels} channels; "
                f"got {x.shape[1]}"
            )
        h = F.gelu(self.gn(self.proj(x)))
        h = self.ms(h)
        h = h.transpose(1, 2)
        return self.out(h)

    def num_tokens(self, length: int) -> int:
        return length // self.patch_size


class MultiModalStems(nn.Module):

    def __init__(
        self,
        d_model: int = 384,
        token_rate: float = 25.0,
        patch_sizes: Optional[Dict[str, int]] = None,
        channels: Optional[Dict[str, int]] = None,
        max_tokens: int = 4096,
        use_sample_rate_embed: bool = True,
    ):
        super().__init__()
        self.d_model = d_model
        self.token_rate = token_rate
        patch_sizes = patch_sizes or {}
        channels = channels or {}
        self.stems = nn.ModuleDict()
        self.patch_sizes: Dict[str, int] = {}
        for m in MODALITIES:
            ps = int(patch_sizes.get(m, 0))
            self.patch_sizes[m] = ps
            self.stems[m] = ModalityStem(
                m, d_model, patch_size=max(ps, 1),
                in_channels=channels.get(m),
            )
        self.modality_embed = nn.Parameter(torch.zeros(len(MODALITIES), d_model))
        nn.init.trunc_normal_(self.modality_embed, std=0.02)
        self.use_sample_rate_embed = use_sample_rate_embed
        if use_sample_rate_embed:
            self.sr_embed = nn.Embedding(16, d_model)
            nn.init.trunc_normal_(self.sr_embed.weight, std=0.02)
        self.register_buffer(
            "pos_embed", get_1d_pos_embed(d_model, max_tokens), persistent=False
        )

    @staticmethod
    def resolve_patch_size(fs: float, token_rate: float) -> int:
        return max(1, int(round(fs / token_rate)))

    def _sr_bucket(self, fs: float) -> int:
        if fs <= 0:
            return 0
        import math

        return max(0, min(15, int(round(math.log2(max(fs, 1.0)))) ))

    def forward(
        self, signal: torch.Tensor, modality: str, fs: float
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        stem = self.stems[modality]
        tokens = stem(signal)
        b, n, _ = tokens.shape
        mi = MODALITIES.index(modality)
        tokens = tokens + self.modality_embed[mi][None, None, :]
        if n <= self.pos_embed.shape[1]:
            tokens = tokens + self.pos_embed[:, :n, :].to(tokens.dtype)
        if self.use_sample_rate_embed:
            sr = torch.full((b,), self._sr_bucket(fs), dtype=torch.long, device=tokens.device)
            tokens = tokens + self.sr_embed(sr)[:, None, :]
        ps = stem.patch_size
        idx = torch.arange(n, device=tokens.device, dtype=torch.float32)
        ts = ((idx + 0.5) * ps) / max(fs, 1e-6)
        timestamps = ts[None, :].expand(b, -1).contiguous()
        return tokens, timestamps
