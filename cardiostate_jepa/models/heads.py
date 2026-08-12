
from __future__ import annotations

import torch
import torch.nn as nn
from torch.autograd import Function


class _GradReverse(Function):
    @staticmethod
    def forward(ctx, x, lambd):
        ctx.lambd = lambd
        return x.view_as(x)

    @staticmethod
    def backward(ctx, grad_output):
        return grad_output.neg() * ctx.lambd, None


def grad_reverse(x: torch.Tensor, lambd: float = 1.0) -> torch.Tensor:
    return _GradReverse.apply(x, lambd)


class GradientReversal(nn.Module):
    def __init__(self, lambd: float = 1.0):
        super().__init__()
        self.lambd = lambd

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return grad_reverse(x, self.lambd)


class PhaseHead(nn.Module):

    def __init__(self, in_dim: int):
        super().__init__()
        self.net = nn.Sequential(nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, 2))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        v = self.net(x)
        return v / v.norm(dim=-1, keepdim=True).clamp_min(1e-6)


class ModalityClassifier(nn.Module):
    def __init__(self, in_dim: int, num_classes: int = 3, reverse: bool = False, lambd: float = 1.0):
        super().__init__()
        self.reverse = reverse
        self.lambd = lambd
        self.net = nn.Sequential(
            nn.Linear(in_dim, in_dim), nn.GELU(), nn.Linear(in_dim, num_classes)
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.reverse:
            x = grad_reverse(x, self.lambd)
        return self.net(x)


class RawReconHead(nn.Module):

    def __init__(self, in_dim: int, patch_size: int, channels: int = 1):
        super().__init__()
        self.channels = channels
        self.patch_size = patch_size
        self.net = nn.Linear(in_dim, channels * patch_size)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, n, _ = x.shape
        return self.net(x).reshape(b, n, self.channels, self.patch_size)
