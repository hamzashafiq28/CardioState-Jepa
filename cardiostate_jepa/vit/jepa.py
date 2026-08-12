
import copy
from typing import Optional

import torch
import torch.nn as nn

from .vit import apply_mask, VisionTransformer
from .predictor import Predictor


class LinearMomentum:

    def __init__(self, start: float, final: float, total_steps: int):
        self.start = start
        self.final = final
        self.total_steps = max(1, total_steps)

    def value(self, step: int) -> float:
        if step >= self.total_steps:
            return self.final
        return self.start + (self.final - self.start) * step / self.total_steps


class ViTJEPA(nn.Module):
    def __init__(
        self,
        encoder: VisionTransformer,
        predictor: Predictor,
        momentum: LinearMomentum,
        verbose: bool = False,
        tokenizer: Optional[nn.Module] = None,
        lead_mask: Optional[object] = None,
    ):
        super().__init__()
        self.encoder = encoder
        self.predictor = predictor
        self.target_encoder = copy.deepcopy(encoder)
        for p in self.target_encoder.parameters():
            p.requires_grad = False
        self.momentum = momentum
        self.verbose = verbose
        self._verbose_count = 0
        if tokenizer is not None:
            object.__setattr__(self, "tokenizer", tokenizer)
        else:
            self.tokenizer = None
        object.__setattr__(self, "lead_mask", lead_mask)

    def _vlog(self, msg: str):
        if self.verbose and self._verbose_count < 2:
            print(f"[vit_jepa.forward] {msg}", flush=True)

    @torch.no_grad()
    def update_target_encoder(self, step: int):
        m = self.momentum.value(step)
        for pt, po in zip(self.target_encoder.parameters(), self.encoder.parameters()):
            pt.data.mul_(m).add_(po.data, alpha=1.0 - m)

    def forward(
        self,
        x: torch.Tensor,
        mask_encoder: torch.Tensor,
        mask_predictor: torch.Tensor,
    ) -> dict:
        self._vlog(
            f"x={tuple(x.shape)} mask_encoder={tuple(mask_encoder.shape)} "
            f"mask_predictor={tuple(mask_predictor.shape)}"
        )

        x_online = x
        lead_mask_b = None
        if self.lead_mask is not None and x.dim() == 3:
            x_online, lead_mask_b = self.lead_mask(tokens=None, ecg_raw=x)
            self._vlog(
                f"lead_mask applied: leads_masked_per_sample="
                f"{lead_mask_b.sum(dim=-1).tolist() if lead_mask_b is not None else None}"
            )

        rvq_l = x.new_zeros(())
        if self.tokenizer is not None:
            tok_full = self.tokenizer(x)
            tok_online = (
                self.tokenizer(x_online) if x_online is not x else tok_full
            )
            x_target_in = tok_full["tokens"]
            x_online_in = tok_online["tokens"]
            self._vlog(f"tokenizer.out={tuple(x_online_in.shape)}")
            rvq_losses = tok_online.get("rvq_losses")
            if rvq_losses is not None:
                rvq_l = rvq_losses.get(
                    "total_commit_loss", x.new_zeros(())
                ) + rvq_losses.get("total_codebook_loss", x.new_zeros(()))
        else:
            x_target_in = x
            x_online_in = x_online

        with torch.no_grad():
            h_full = self.target_encoder(x_target_in)
            h = apply_mask(h_full, mask_predictor)

        z_enc = self.encoder(x_online_in, mask_encoder)
        z = self.predictor(z_enc, mask_encoder, mask_predictor)

        self._vlog(
            f"encoder.out={tuple(z_enc.shape)} predictor.out={tuple(z.shape)} "
            f"target_masked={tuple(h.shape)} target_full={tuple(h_full.shape)}"
        )

        loss = torch.mean(torch.abs(z - h))
        zero = x.new_zeros(())
        self._vlog(
            f"jepa_loss={loss.detach().item():.4f} "
            f"rvq_loss={rvq_l.detach().item():.4f}"
        )
        self._verbose_count += 1
        return {
            "jepa_loss": loss,
            "total_loss": loss,
            "physics_loss": zero,
            "rvq_loss": rvq_l,
            "predicted_targets": z,
            "true_targets": h,
        }
