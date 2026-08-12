
from __future__ import annotations

from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F

from ..vit.vit import get_1d_pos_embed
from .transformer import TransformerEncoder


def sample_context_target(
    n_tokens: int,
    batch: int,
    *,
    mask_ratio_range: Tuple[float, float] = (0.4, 0.6),
    n_target_blocks: int = 4,
    min_keep: int = 4,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lo, hi = mask_ratio_range
    r = float(torch.empty(1).uniform_(lo, hi, generator=generator).item())
    n_keep = max(min_keep, int(round((1.0 - r) * n_tokens)))
    n_keep = min(n_keep, n_tokens - 1)
    n_pred = n_tokens - n_keep
    ctx, tgt = [], []
    for _ in range(batch):
        perm = torch.randperm(n_tokens, generator=generator)
        ctx.append(perm[:n_keep])
        tgt.append(perm[n_keep:n_keep + n_pred])
    return (
        torch.stack(ctx, 0).to(device),
        torch.stack(tgt, 0).to(device),
    )


def sample_multiblock(
    n_tokens: int,
    batch: int,
    *,
    n_target_blocks: int = 4,
    target_scale: Tuple[float, float] = (0.19, 0.21),
    min_block: int = 2,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    lo, hi = target_scale
    n_blk = max(1, n_target_blocks)
    seg = max(2, n_tokens // n_blk)
    blk = int(round(float(torch.empty(1).uniform_(lo, hi, generator=generator).item()) * n_tokens))
    blk = max(min_block, min(blk, seg - 1))
    k_target = n_blk * blk
    ctx, tgt = [], []
    for _ in range(batch):
        mask = torch.zeros(n_tokens, dtype=torch.bool)
        for i in range(n_blk):
            seg_lo = i * seg
            seg_hi = min((i + 1) * seg, n_tokens) - blk
            seg_hi = max(seg_lo, seg_hi)
            s = int(torch.randint(seg_lo, seg_hi + 1, (1,), generator=generator).item())
            mask[s:s + blk] = True
        t_idx = torch.nonzero(mask, as_tuple=False).squeeze(-1)
        c_idx = torch.nonzero(~mask, as_tuple=False).squeeze(-1)
        tgt.append(t_idx[:k_target])
        ctx.append(c_idx)
    kc = min(len(c) for c in ctx)
    ctx = [c[:kc] for c in ctx]
    return torch.stack(ctx, 0).to(device), torch.stack(tgt, 0).to(device)


def sample_beat_blocks(
    beats,
    n_tokens: int,
    batch: int,
    *,
    mask_ratio_range: Tuple[float, float] = (0.45, 0.75),
    min_keep: int = 4,
    device: torch.device = torch.device("cpu"),
    generator: Optional[torch.Generator] = None,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Beat-wise I-JEPA target sampling with a FIXED target size.

    `beats` is a per-sample list of beat token indices (R-peaks / upstrokes / S1).
    Pick one mask ratio r for the batch -> Kt = round(r * n_tokens), the same for
    every sample (so a low-beat window can't drag the whole batch down, the way a
    per-sample-min truncation did). Per sample, tokens are prioritised:
    whole cardiac cycles first (in random order), then the remaining edge tokens.
    The first Kt become targets; the rest are context. If a window has too few
    whole cycles to fill Kt, the fill spills past the cycles (partial masking) so
    every sample still masks exactly Kt tokens. <2 beats -> a random contiguous
    block of Kt. Returns (ctx_idx (B, n-Kt), tgt_idx (B, Kt)).
    """
    lo, hi = mask_ratio_range
    r = float(torch.empty(1).uniform_(lo, hi, generator=generator).item())
    kt = min(max(1, int(round(r * n_tokens))), n_tokens - min_keep)  # fixed across batch
    all_tok = torch.arange(n_tokens)
    tgt_rows, ctx_rows = [], []
    for b in range(batch):
        row = beats[b] if (beats is not None and b < len(beats) and beats[b] is not None) else []
        bts = sorted({int(i) for i in row if 0 <= int(i) < n_tokens})
        if len(bts) >= 2:
            # disjoint cycles [bts[j], bts[j+1]); random cycle order, then edge tokens
            order = torch.randperm(len(bts) - 1, generator=generator).tolist()
            cyc_parts = [torch.arange(bts[j], bts[j + 1]) for j in order]
            cyc_tok = torch.cat(cyc_parts) if cyc_parts else all_tok[:0]
            in_cyc = torch.zeros(n_tokens, dtype=torch.bool)
            in_cyc[cyc_tok] = True
            edge = all_tok[~in_cyc]
            edge = edge[torch.randperm(edge.numel(), generator=generator)]
            priority = torch.cat([cyc_tok, edge])          # cycles first, then fill
        else:
            length = min(n_tokens, max(kt, 2))
            s = int(torch.randint(0, max(1, n_tokens - length + 1), (1,), generator=generator).item())
            block = torch.arange(s, min(s + length, n_tokens))
            rest = torch.cat([all_tok[:s], all_tok[min(s + length, n_tokens):]])
            priority = torch.cat([block, rest])
        tgt_rows.append(torch.sort(priority[:kt]).values)
        ctx_rows.append(torch.sort(priority[kt:]).values)
    tgt = torch.stack(tgt_rows, 0).to(device)
    ctx = torch.stack(ctx_rows, 0).to(device)
    return ctx, tgt


def _gather(x: torch.Tensor, idx: torch.Tensor) -> torch.Tensor:
    b, _, d = x.shape
    return torch.gather(x, 1, idx.unsqueeze(-1).expand(b, idx.shape[1], d))


@dataclass
class IJEPAOutput:
    loss: torch.Tensor
    context_idx: torch.Tensor
    target_idx: torch.Tensor


class IJEPAHead(nn.Module):

    def __init__(
        self,
        d_model: int,
        depth: int = 6,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        max_tokens: int = 1024,
        beta: float = 1.0,
    ):
        super().__init__()
        self.predictor = TransformerEncoder(
            dim=d_model, depth=depth, num_heads=num_heads, mlp_ratio=mlp_ratio, bias=True
        )
        self.mask_token = nn.Parameter(torch.zeros(d_model))
        nn.init.trunc_normal_(self.mask_token, std=0.02)
        self.register_buffer("pos_embed", get_1d_pos_embed(d_model, max_tokens), persistent=False)
        self.beta = beta

    def predict(
        self, z_ctx: torch.Tensor, context_idx: torch.Tensor, target_idx: torch.Tensor
    ) -> torch.Tensor:
        b, kc, d = z_ctx.shape
        kt = target_idx.shape[1]
        pos = self.pos_embed.to(z_ctx.dtype)
        tgt_pos = pos[0][target_idx]
        queries = self.mask_token.view(1, 1, d) + tgt_pos
        x = torch.cat([z_ctx, queries], dim=1)
        x = self.predictor(x)
        return x[:, kc:]

    def forward(
        self,
        tokens: torch.Tensor,
        encoder: nn.Module,
        target_encoder: nn.Module,
        context_idx: torch.Tensor,
        target_idx: torch.Tensor,
    ) -> IJEPAOutput:
        z_ctx = encoder(_gather(tokens, context_idx))
        pred = self.predict(z_ctx, context_idx, target_idx)
        with torch.no_grad():
            h_full = target_encoder(tokens)
            target = _gather(h_full, target_idx)
        loss = F.l1_loss(pred, target.detach())
        return IJEPAOutput(loss=loss, context_idx=context_idx, target_idx=target_idx)
