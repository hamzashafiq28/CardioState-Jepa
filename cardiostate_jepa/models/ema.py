
from __future__ import annotations

import copy

import torch
import torch.nn as nn


class LinearMomentum:

    def __init__(self, start: float = 0.996, final: float = 0.9999, total_steps: int = 100_000):
        self.start = float(start)
        self.final = float(final)
        self.total_steps = max(1, int(total_steps))

    def value(self, step: int) -> float:
        t = min(max(step, 0), self.total_steps) / self.total_steps
        return self.start + (self.final - self.start) * t


class EMATarget(nn.Module):

    def __init__(self, online: nn.Module):
        super().__init__()
        self.module = copy.deepcopy(online)
        for p in self.module.parameters():
            p.requires_grad_(False)
        self.module.eval()

    def train(self, mode: bool = True):
        super().train(False)
        self.module.eval()
        return self

    @torch.no_grad()
    def update(self, online: nn.Module, momentum: float) -> None:
        for pt, po in zip(self.module.parameters(), online.parameters()):
            pt.mul_(momentum).add_(po.detach(), alpha=1.0 - momentum)
        for bt, bo in zip(self.module.buffers(), online.buffers()):
            bt.copy_(bo)

    def forward(self, *args, **kwargs):
        with torch.no_grad():
            return self.module(*args, **kwargs)
