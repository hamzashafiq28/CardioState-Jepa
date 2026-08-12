
from __future__ import annotations

from typing import Dict, Tuple

import torch
import torch.nn as nn

DelayDict = Dict[Tuple[str, str], torch.Tensor]


def _mean_abs(x: torch.Tensor) -> torch.Tensor:
    return x.abs().mean() if x.numel() else x.new_zeros(())


def _per_sample(d: torch.Tensor) -> torch.Tensor:
    return d.mean(dim=-1) if d.dim() >= 2 else d


class DelayConsistencyLoss(nn.Module):
    def __init__(self, smooth_weight: float = 0.1):
        super().__init__()
        self.smooth_weight = smooth_weight

    def forward(self, delays: DelayDict) -> Dict[str, torch.Tensor]:
        device = next(iter(delays.values())).device if delays else torch.device("cpu")
        zero = torch.zeros((), device=device)
        anti = zero.clone()
        n_anti = 0
        seen = set()
        for (m, n), d_mn in delays.items():
            if (n, m) in delays and (m, n) not in seen and (n, m) not in seen:
                anti = anti + _mean_abs(_per_sample(d_mn) + _per_sample(delays[(n, m)]))
                seen.add((m, n))
                n_anti += 1
        anti = anti / max(1, n_anti)

        smooth = zero.clone()
        n_s = 0
        for d in delays.values():
            if d.dim() >= 2 and d.shape[-1] > 1:
                smooth = smooth + (d[..., 1:] - d[..., :-1]).abs().mean()
                n_s += 1
        smooth = smooth / max(1, n_s)

        trans = zero.clone()
        key_ep, key_ec, key_cp = ("ecg", "ppg"), ("ecg", "pcg"), ("pcg", "ppg")
        if all(k in delays for k in (key_ep, key_ec, key_cp)):
            d_ep = delays[key_ep].mean(dim=-1) if delays[key_ep].dim() >= 2 else delays[key_ep]
            d_ec = delays[key_ec].mean(dim=-1) if delays[key_ec].dim() >= 2 else delays[key_ec]
            d_cp = delays[key_cp].mean(dim=-1) if delays[key_cp].dim() >= 2 else delays[key_cp]
            trans = (d_ep - d_ec - d_cp).abs().mean()

        total = anti + trans + self.smooth_weight * smooth
        return {
            "delay_anti": anti,
            "delay_trans": trans,
            "delay_smooth": smooth,
            "delay": total,
        }
