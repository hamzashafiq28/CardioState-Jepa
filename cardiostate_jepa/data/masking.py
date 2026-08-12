
from __future__ import annotations

from typing import List, Optional

import torch

from .schemas import MaskConfig


class TokenMaskGenerator:

    def __init__(self, cfg: Optional[MaskConfig] = None) -> None:
        self.cfg = cfg or MaskConfig()

    def _generator(self, device: torch.device, step_seed: Optional[int]) -> torch.Generator:
        g = torch.Generator(device="cpu")
        if self.cfg.seed is not None:
            g.manual_seed(int(self.cfg.seed))
        elif step_seed is not None:
            g.manual_seed(int(step_seed))
        return g

    def generate(
        self,
        n_tokens: int,
        batch_size: int,
        *,
        device: torch.device | str = "cpu",
        beats: Optional[List[List[int]]] = None,
        step_seed: Optional[int] = None,
    ) -> torch.Tensor:
        device = torch.device(device)
        if n_tokens < 2:
            return torch.zeros(batch_size, max(n_tokens, 1), dtype=torch.bool, device=device)
        g = self._generator(device, step_seed)
        mix = torch.tensor(self.cfg.block_mixture[:3], dtype=torch.float32)
        if self.cfg.random_only:
            mix = torch.tensor([1.0, 0.0, 0.0])
        mix = mix / mix.sum().clamp_min(1e-8)
        masks = torch.zeros(batch_size, n_tokens, dtype=torch.bool)

        lo, hi = self.cfg.ratio_range
        for b in range(batch_size):
            r = float(torch.empty(1).uniform_(lo, hi, generator=g).item())
            target = max(1, int(round(r * n_tokens)))
            kind = int(torch.multinomial(mix, 1, generator=g).item())
            if kind == 1 and beats is not None and b < len(beats) and len(beats[b]) >= 2:
                self._beat_blocks(masks[b], beats[b], target, n_tokens, g)
            elif kind == 2:
                self._long_block(masks[b], target, n_tokens, g)
            else:
                self._random_blocks(masks[b], target, n_tokens, g)
            self._repair(masks[b], target, n_tokens, g)
        return masks.to(device)

    def _random_blocks(self, row, target, n, g) -> None:
        block = max(self.cfg.min_block, 1)
        count = 0
        guard = 0
        while count < target and guard < 4 * n:
            start = int(torch.randint(0, n, (1,), generator=g).item())
            end = min(n, start + block)
            newly = int((~row[start:end]).sum().item())
            row[start:end] = True
            count += newly
            guard += 1

    def _long_block(self, row, target, n, g) -> None:
        length = min(n, max(target, self.cfg.min_block))
        start = int(torch.randint(0, max(1, n - length + 1), (1,), generator=g).item())
        row[start : start + length] = True

    def _beat_blocks(self, row, beat_idx, target, n, g) -> None:
        beats = sorted(int(i) for i in beat_idx if 0 <= int(i) < n)
        if len(beats) < 2:
            self._random_blocks(row, target, n, g)
            return
        order = torch.randperm(len(beats) - 1, generator=g).tolist()
        count = 0
        for j in order:
            if count >= target:
                break
            a, b = beats[j], beats[j + 1]
            row[a:b] = True
            count += b - a

    def _repair(self, row, target, n, g) -> None:
        n_masked = int(row.sum().item())
        if n_masked == 0:
            idx = int(torch.randint(0, n, (1,), generator=g).item())
            row[idx] = True
        elif n_masked >= n:
            row[int(torch.randint(0, n, (1,), generator=g).item())] = False


def make_mask_config(cfg: dict | None) -> MaskConfig:
    if not cfg:
        return MaskConfig()
    return MaskConfig(
        ratio_range=tuple(cfg.get("ratio_range", (0.45, 0.75))),
        block_mixture=tuple(cfg.get("block_mixture", (0.35, 0.30, 0.20, 0.15))),
        min_block=int(cfg.get("min_block", 4)),
        seed=cfg.get("seed"),
        allow_modality_dropout=bool(cfg.get("allow_modality_dropout", True)),
        random_only=bool(cfg.get("random_only", False)),
    )
