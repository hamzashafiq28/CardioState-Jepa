
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

_NEG_INF = -1e9


@dataclass
class AlignerOutput:
    delay: torch.Tensor
    aligned_target: torch.Tensor
    confidence: torch.Tensor
    attention: Optional[torch.Tensor]
    valid: torch.Tensor


class DelayAligner(nn.Module):
    def __init__(
        self,
        dim: int,
        mode: str = "learned_local",
        max_lag_sec: float = 0.5,
        temperature: float = 1.0,
        entropy_reg: float = 0.0,
        return_attention: bool = False,
        delay_sigma_sec: float = 0.04,
    ):
        super().__init__()
        valid_modes = {
            "learned_local",
            "same_timestamp",
            "fixed_cross_correlation",
            "event_based_oracle",
            "disabled",
            "learned_delay",
        }
        if mode not in valid_modes:
            raise ValueError(f"unknown aligner mode {mode!r}; expected {valid_modes}")
        self.mode = mode
        self.dim = dim
        self.max_lag = float(max_lag_sec)
        self.temperature = float(temperature)
        self.entropy_reg = float(entropy_reg)
        self.return_attention = return_attention
        self.delay_sigma = float(delay_sigma_sec)
        if mode in ("learned_local", "fixed_cross_correlation"):
            self.q = nn.Linear(dim, dim, bias=False)
            self.k = nn.Linear(dim, dim, bias=False)
        if mode == "learned_delay":
            # regress a per-token delay tau in (-max_lag, max_lag) from z_m; the
            # cross-modal target is then gathered at t_m + tau (delay-shifted),
            # so a correct tau yields a better target -> supervision (delay_sup)
            # and the cross loss cooperate instead of pinning tau at 0.
            self.delay_head = nn.Sequential(
                nn.Linear(dim, dim), nn.GELU(), nn.Linear(dim, 1)
            )

    def _band_mask(self, t_m: torch.Tensor, t_n: torch.Tensor, valid_n: Optional[torch.Tensor]) -> torch.Tensor:
        dt = t_n[:, None, :] - t_m[:, :, None]
        band = dt.abs() <= self.max_lag
        if valid_n is not None:
            vn = valid_n.bool()
            if vn.dim() == 1:
                vn = vn[:, None].expand(-1, t_n.shape[1])
            band = band & vn[:, None, :]
        return band, dt

    def forward(
        self,
        z_m: torch.Tensor,
        t_m: torch.Tensor,
        z_n: torch.Tensor,
        t_n: torch.Tensor,
        valid_m: Optional[torch.Tensor] = None,
        valid_n: Optional[torch.Tensor] = None,
    ) -> AlignerOutput:
        b, n_m, d = z_m.shape
        n_n = z_n.shape[1]
        band, dt = self._band_mask(t_m, t_n, valid_n)
        any_cand = band.any(dim=-1)

        if self.mode == "disabled":
            attn = self._nearest(dt, band)
            aligned = torch.bmm(attn, z_n)
            delay = torch.zeros(b, n_m, device=z_m.device, dtype=z_m.dtype)
            conf = any_cand.to(z_m.dtype)
            return AlignerOutput(delay, aligned, conf, attn if self.return_attention else None, any_cand)

        if self.mode == "learned_delay":
            tau = self.max_lag * torch.tanh(self.delay_head(z_m).squeeze(-1))   # (b, n_m)
            sigma = max(self.delay_sigma, 1e-4)
            logits = -0.5 * ((dt - tau[:, :, None]) / sigma) ** 2               # Gaussian at t_m + tau
            logits = logits.masked_fill(~band, _NEG_INF)
            attn = torch.softmax(logits, dim=-1)
            attn = torch.where(any_cand[:, :, None], attn, torch.zeros_like(attn))
            aligned = torch.bmm(attn, z_n)
            conf = self._confidence(attn, band, any_cand)
            return AlignerOutput(
                delay=tau,
                aligned_target=aligned,
                confidence=conf,
                attention=attn if self.return_attention else None,
                valid=any_cand,
            )

        if self.mode == "same_timestamp":
            attn = self._nearest(dt, band)
        elif self.mode == "event_based_oracle":
            attn = self._nearest(dt, band)
        else:
            q = self.q(z_m)
            k = self.k(z_n)
            logits = torch.bmm(q, k.transpose(1, 2)) / (self.dim ** 0.5)
            logits = logits / max(self.temperature, 1e-6)
            if self.mode == "fixed_cross_correlation":
                global_logits = logits.masked_fill(~band, _NEG_INF)
                lag_bias = self._global_lag_bias(global_logits, dt, band)
                logits = logits + lag_bias
            logits = logits.masked_fill(~band, _NEG_INF)
            attn = torch.softmax(logits, dim=-1)
            attn = torch.where(any_cand[:, :, None], attn, torch.zeros_like(attn))

        delay = (attn * dt).sum(dim=-1)
        aligned = torch.bmm(attn, z_n)
        conf = self._confidence(attn, band, any_cand)
        return AlignerOutput(
            delay=delay,
            aligned_target=aligned,
            confidence=conf,
            attention=attn if self.return_attention else None,
            valid=any_cand,
        )

    @staticmethod
    def _nearest(dt: torch.Tensor, band: torch.Tensor) -> torch.Tensor:
        masked = dt.abs().masked_fill(~band, 1e9)
        idx = masked.argmin(dim=-1, keepdim=True)
        attn = torch.zeros_like(dt)
        attn.scatter_(-1, idx, 1.0)
        attn = torch.where(band.any(-1, keepdim=True), attn, torch.zeros_like(attn))
        return attn

    @staticmethod
    def _global_lag_bias(logits, dt, band) -> torch.Tensor:
        w = torch.softmax(logits.flatten(1), dim=-1).view_as(logits)
        lag = (w * dt).sum(dim=(1, 2), keepdim=True)
        sigma = 0.05
        return -0.5 * ((dt - lag) / sigma) ** 2 * band.float()

    def _confidence(self, attn, band, any_cand) -> torch.Tensor:
        n_cand = band.sum(dim=-1).clamp_min(1).float()
        p = attn.clamp_min(1e-9)
        ent = -(p * p.log()).sum(dim=-1)
        max_ent = n_cand.log().clamp_min(1e-6)
        conf = 1.0 - (ent / max_ent)
        return torch.where(any_cand, conf, torch.zeros_like(conf))

    def entropy_penalty(self, out: AlignerOutput) -> torch.Tensor:
        if self.entropy_reg <= 0 or out.attention is None:
            return torch.zeros((), device=out.delay.device)
        p = out.attention.clamp_min(1e-9)
        ent = -(p * p.log()).sum(-1)
        return self.entropy_reg * ent[out.valid].mean() if out.valid.any() else torch.zeros((), device=out.delay.device)
