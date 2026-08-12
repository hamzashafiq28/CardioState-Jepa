
from __future__ import annotations

import math
from pathlib import Path
from typing import Dict, Optional

import torch

from ..data.schemas import MultimodalBatch
from .checkpointing import load_checkpoint, save_checkpoint
from .logging import RunLogger


def lr_at_step(step: int, total_steps: int, warmup: int, lr: float, final_lr: float) -> float:
    if step < warmup:
        return lr * (step + 1) / max(1, warmup)
    progress = (step - warmup) / max(1, total_steps - warmup)
    progress = min(1.0, max(0.0, progress))
    return final_lr + 0.5 * (lr - final_lr) * (1 + math.cos(math.pi * progress))


def build_optimizer(model: torch.nn.Module, cfg: dict) -> torch.optim.Optimizer:
    aligner_mult = float(cfg.get("aligner_lr_mult", 1.0))
    decay, no_decay, al_decay, al_no_decay = [], [], [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        is_aligner = aligner_mult != 1.0 and name.startswith("aligner.")
        if p.ndim <= 1 or name.endswith(".bias"):
            (al_no_decay if is_aligner else no_decay).append(p)
        else:
            (al_decay if is_aligner else decay).append(p)
    wd = float(cfg.get("weight_decay", 0.05))
    groups = [
        {"params": decay, "weight_decay": wd, "lr_mult": 1.0},
        {"params": no_decay, "weight_decay": 0.0, "lr_mult": 1.0},
    ]
    if al_decay or al_no_decay:
        groups += [
            {"params": al_decay, "weight_decay": wd, "lr_mult": aligner_mult},
            {"params": al_no_decay, "weight_decay": 0.0, "lr_mult": aligner_mult},
        ]
    return torch.optim.AdamW(
        groups,
        lr=float(cfg.get("lr", 1.5e-4)),
        betas=tuple(cfg.get("opt_betas", (0.9, 0.95))),
        eps=float(cfg.get("opt_eps", 1e-8)),
    )


class Trainer:
    def __init__(
        self,
        model: torch.nn.Module,
        loader,
        cfg: dict,
        *,
        device: str = "cpu",
        logger: Optional[RunLogger] = None,
    ):
        self.model = model.to(device)
        self.loader = loader
        self.cfg = cfg
        self.device = torch.device(device)
        self.logger = logger
        self.optimizer = build_optimizer(self.model, cfg)
        self.num_epochs = int(cfg.get("num_epochs", 1))
        self.steps_per_epoch = len(loader)
        self.total_steps = self.num_epochs * self.steps_per_epoch
        self.warmup = int(cfg.get("warmup_steps", 0))
        self.lr = float(cfg.get("lr", 1.5e-4))
        self.final_lr = float(cfg.get("final_lr", 1e-6))
        self.grad_clip = float(cfg.get("gradient_clip", 1.0))
        self.log_every = int(cfg.get("log_every_steps", 50))
        self.save_every = int(cfg.get("save_every_steps", 1000))
        self.amp = bool(cfg.get("amp", False)) and self.device.type == "cuda"
        self.amp_dtype = torch.bfloat16 if str(cfg.get("amp_dtype", "bfloat16")) == "bfloat16" else torch.float16
        _use_scaler = self.amp and self.amp_dtype == torch.float16
        try:
            self.scaler = torch.amp.GradScaler("cuda", enabled=_use_scaler)
        except (AttributeError, TypeError):
            self.scaler = torch.cuda.amp.GradScaler(enabled=_use_scaler)
        self.global_step = 0
        self.start_epoch = 0
        self._best = float("inf")
        self._nan_skips = 0

    def _set_lr(self, lr: float) -> None:
        for g in self.optimizer.param_groups:
            g["lr"] = lr * g.get("lr_mult", 1.0)

    def _to_device(self, batch: MultimodalBatch) -> MultimodalBatch:
        return batch.to(self.device)

    def train_step(self, batch: MultimodalBatch) -> Dict[str, float]:
        self.model.train()
        lr = lr_at_step(self.global_step, self.total_steps, self.warmup, self.lr, self.final_lr)
        self._set_lr(lr)
        self.optimizer.zero_grad(set_to_none=True)
        batch = self._to_device(batch)
        with torch.autocast(device_type="cuda", dtype=self.amp_dtype, enabled=self.amp):
            out = self.model(batch, compute_loss=True, step=self.global_step)
        loss = out.loss

        if not torch.isfinite(loss):
            self.optimizer.zero_grad(set_to_none=True)
            self._nan_skips += 1
            rec = {"step": self.global_step, "lr": lr, "loss": float("nan"), "nan_skipped": 1}
            rec["modality"] = batch.metadata.get("modality_tag", "?")
            if self._nan_skips <= 5 or self._nan_skips % 50 == 0:
                print(f"[warn] non-finite loss at step {self.global_step} "
                      f"(modality={rec['modality']}); skipped update "
                      f"(total skips={self._nan_skips})", flush=True)
            return rec

        if self.amp and self.amp_dtype == torch.float16:
            self.scaler.scale(loss).backward()
            if self.grad_clip > 0:
                self.scaler.unscale_(self.optimizer)
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.scaler.step(self.optimizer)
            self.scaler.update()
        else:
            loss.backward()
            if self.grad_clip > 0:
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.grad_clip)
            self.optimizer.step()
        self.model.update_target(self.global_step)
        rec = {"step": self.global_step, "lr": lr, "loss": float(loss.detach())}
        rec.update({f"loss/{k}": float(v.detach()) for k, v in out.losses.items()})
        # estimated inter-modal delay per directed pair, in ms (only present for
        # paired/tri batches with an aligner) -> visible in the step line so you
        # can watch whether tau moves off ~0 toward the physiological delay.
        for (m, n), d in getattr(out, "delay_estimates", {}).items():
            rec[f"delayms/{m}->{n}"] = float(d.detach().mean()) * 1000.0
        rec["modality"] = batch.metadata.get("modality_tag", "?")
        return rec

    def _format_log(self, rec: Dict[str, float], dt: float, bs: int) -> str:
        comps = " ".join(
            f"{k.split('/')[1]}={rec[k]:.3f}"
            for k in rec if k.startswith("loss/")
        )
        delays = " ".join(
            f"{k.split('/')[1]}={rec[k]:.0f}ms"
            for k in rec if k.startswith("delayms/")
        )
        ips = (self.log_every * bs) / dt if dt > 0 else 0.0
        pct = 100.0 * self.global_step / max(1, self.total_steps)
        tail = f" | tau {delays}" if delays else ""
        return (
            f"[step {self.global_step}/{self.total_steps} {pct:4.1f}%] "
            f"loss={rec['loss']:.4f} lr={rec['lr']:.2e} "
            f"{rec.get('modality','?')} | {comps} | {ips:.0f} win/s{tail}"
        )

    def fit(self) -> Dict[str, float]:
        import time

        last_rec: Dict[str, float] = {}
        bs = int(self.cfg.get("batch_size", 0)) or 1
        t_win = time.time()
        print(f"[train] total_steps={self.total_steps} warmup={self.warmup} "
              f"log_every={self.log_every} save_every={self.save_every} device={self.device}",
              flush=True)
        for epoch in range(self.start_epoch, self.num_epochs):
            for batch in self.loader:
                rec = self.train_step(batch)
                last_rec = rec
                if self.global_step % self.log_every == 0:
                    dt = time.time() - t_win
                    print(self._format_log(rec, dt, bs), flush=True)
                    t_win = time.time()
                    if self.logger:
                        self.logger.log_step({k: v for k, v in rec.items() if k != "modality"})
                if self.save_every and self.global_step > 0 and self.global_step % self.save_every == 0:
                    self.save("ckpt_latest", epoch)
                    if last_rec["loss"] < self._best:
                        self._best = last_rec["loss"]
                        self.save("ckpt_best", epoch)
                    print(f"[ckpt] step {self.global_step} -> ckpt_latest "
                          f"(best loss {self._best:.4f})", flush=True)
                self.global_step += 1
            self.save("ckpt_latest", epoch + 1)
        self.save("ckpt_final", self.num_epochs)
        if self.logger:
            self.logger.finalize({"final_loss": last_rec.get("loss"), "best_loss": self._best,
                                  "steps": self.global_step})
        print(f"[done] steps={self.global_step} final_loss={last_rec.get('loss'):.4f} "
              f"best_loss={self._best:.4f}", flush=True)
        return last_rec

    def save(self, name: str, epoch: int) -> Optional[Path]:
        if self.logger is None:
            return None
        path = self.logger.checkpoint_dir / name
        full_cfg = {"model": getattr(self.model, "cfg", None), "training": self.cfg}
        save_checkpoint(
            path, model=self.model, optimizer=self.optimizer, scaler=self.scaler,
            step=self.global_step, epoch=epoch, config=full_cfg,
        )
        return path

    def resume(self, path: str) -> None:
        info = load_checkpoint(path, model=self.model, optimizer=self.optimizer, scaler=self.scaler)
        self.global_step = info["step"]
        self.start_epoch = info["epoch"]
