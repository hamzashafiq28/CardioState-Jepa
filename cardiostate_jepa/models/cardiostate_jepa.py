
from __future__ import annotations

import copy
from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ..data.masking import TokenMaskGenerator
from ..data.schemas import MODALITIES, CardioStateOutput, MaskConfig, MultimodalBatch
from ..losses.jepa import CrossModalJEPALoss, IntraModalJEPALoss
from ..losses.delay_consistency import DelayConsistencyLoss
from ..losses.missing_modality import MissingModalityLoss
from ..losses.phase import PhaseLoss
from ..losses.shared_private import SharedPrivateSeparationLoss, orthogonality
from ..losses.total import LossWeights, TotalLoss
from ..vit.vit import get_1d_pos_embed
import torch.nn.functional as F

from .aggregator import CanonicalAggregator
from .delay_aligner import DelayAligner
from .ijepa import IJEPAHead, _gather, sample_beat_blocks, sample_context_target, sample_multiblock
from .ema import EMATarget, LinearMomentum
from .heads import ModalityClassifier, PhaseHead
from .predictor import Predictor
from .projectors import SharedPrivateProjector
from .stems import MultiModalStems
from .transformer import TransformerEncoder


class _Core(nn.Module):

    def __init__(self, stems: MultiModalStems, encoder: TransformerEncoder, projector: SharedPrivateProjector):
        super().__init__()
        self.stems = stems
        self.encoder = encoder
        self.projector = projector

    def tokenize(self, signal: torch.Tensor, modality: str, fs: float):
        return self.stems(signal, modality, fs)

    def encode(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.encoder(tokens)


def _default_cfg() -> dict:
    return {
        "d_model": 384,
        "token_rate": 25.0,
        "encoder": {"depth": 12, "num_heads": 6, "mlp_ratio": 4.0, "drop_path": 0.0},
        "predictor": {"depth": 4, "num_heads": 6, "mlp_ratio": 4.0, "use_delay_embed": True},
        "intra_objective": "ijepa",
        "ijepa": {"depth": 6, "num_heads": 6, "mlp_ratio": 4.0,
                  "mask_mode": "multiblock", "n_target_blocks": 4,
                  "target_scale": (0.19, 0.21), "mask_ratio_range": (0.4, 0.6)},
        "shared_dim": 256,
        "private_dim": 128,
        "projector_depth": 2,
        "patch_sizes": {},
        "channels": {"ecg": 12, "ppg": 1, "pcg": 1},
        "aligner": {"mode": "learned_local", "max_lag_sec": 0.5, "temperature": 1.0, "entropy_reg": 0.0},
        "aggregator": {"mode": "quality_weighted"},
        "ema": {"start": 0.998, "final": 0.9999, "total_steps": 100000},
        "phase": {"enabled": True},
        "shared_private": {"private_modality": True, "shared_adversarial": False, "adv_lambda": 1.0},
        "lambda_private_prediction": 0.5,
        "raw_recon": False,
        "mask": {},
    }


def _merge(base: dict, override: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = _merge(out[k], v)
        else:
            out[k] = v
    return out


class CardioStateJEPA(nn.Module):
    def __init__(self, cfg: Optional[dict] = None):
        super().__init__()
        cfg = _merge(_default_cfg(), cfg)
        self.cfg = cfg
        d = int(cfg["d_model"])
        self.d_model = d
        self.shared_dim = int(cfg["shared_dim"])
        self.private_dim = int(cfg["private_dim"])

        stems = MultiModalStems(
            d_model=d,
            token_rate=float(cfg["token_rate"]),
            patch_sizes=cfg.get("patch_sizes"),
            channels=cfg.get("channels"),
        )
        enc = cfg["encoder"]
        encoder = TransformerEncoder(
            dim=d, depth=int(enc["depth"]), num_heads=int(enc["num_heads"]),
            mlp_ratio=float(enc["mlp_ratio"]), drop_path=float(enc.get("drop_path", 0.0)),
        )
        projector = SharedPrivateProjector(
            d_model=d, shared_dim=self.shared_dim, private_dim=self.private_dim,
            depth=int(cfg["projector_depth"]),
        )
        self.core = _Core(stems, encoder, projector)
        self.target = EMATarget(self.core)
        self.momentum = LinearMomentum(**cfg["ema"])

        pr = cfg["predictor"]
        self.predictor = Predictor(
            d_model=d, depth=int(pr["depth"]), num_heads=int(pr["num_heads"]),
            mlp_ratio=float(pr["mlp_ratio"]), shared_dim=self.shared_dim,
            private_dim=self.private_dim, use_delay_embed=bool(pr["use_delay_embed"]),
            predictor_dim=pr.get("dim"),
        )
        self.intra_objective = str(cfg.get("intra_objective", "ijepa"))
        ij = cfg.get("ijepa", {})
        self.ijepa_cfg = {
            "mask_mode": str(ij.get("mask_mode", "multiblock")),
            "n_target_blocks": int(ij.get("n_target_blocks", 4)),
            "target_scale": tuple(ij.get("target_scale", (0.10, 0.20))),
            "mask_ratio_range": tuple(ij.get("mask_ratio_range", (0.4, 0.6))),
            "beat_mask_ratio": tuple(ij.get("beat_mask_ratio", (0.45, 0.75))),
            "mix_probs": list(ij.get("mix_probs", (0.35, 0.30, 0.20))),  # random / beat / long
        }
        self.ijepa = IJEPAHead(
            d, depth=int(ij.get("depth", 6)), num_heads=int(ij.get("num_heads", 6)),
            mlp_ratio=float(ij.get("mlp_ratio", 4.0)), max_tokens=4096,
        )
        _acfg = dict(cfg["aligner"])
        self.supervise_delay = bool(_acfg.pop("supervise_delay", False))
        self.sup_huber_delta = float(_acfg.pop("sup_huber_delta", 0.05))
        self.aligner = DelayAligner(self.shared_dim, **_acfg)
        self.aggregator = CanonicalAggregator(self.shared_dim, **cfg["aggregator"])
        self.mask_token = nn.Parameter(torch.zeros(d))
        nn.init.trunc_normal_(self.mask_token, std=0.02)

        self.use_phase = bool(cfg["phase"]["enabled"])
        if self.use_phase:
            self.phase_head = PhaseHead(self.shared_dim)
            self.phase_loss = PhaseLoss()
        _aa = cfg.get("anchor_aux", {}) or {}
        self.use_anchor_aux = bool(_aa.get("enabled", False))
        if self.use_anchor_aux:
            self.beat_head = nn.Linear(self.shared_dim, 1)
            self.interval_head = nn.Linear(self.shared_dim, 1)
            self.beat_sigma_sec = float(_aa.get("beat_sigma_sec", 0.08))
        sp = cfg["shared_private"]
        self.use_private_mod = bool(sp["private_modality"])
        self.use_shared_adv = bool(sp["shared_adversarial"])
        if self.use_private_mod:
            self.private_mod_clf = ModalityClassifier(self.private_dim, len(MODALITIES))
        if self.use_shared_adv:
            self.shared_adv_clf = ModalityClassifier(
                self.shared_dim, len(MODALITIES), reverse=True, lambd=float(sp["adv_lambda"])
            )

        self.intra_loss = IntraModalJEPALoss(lambda_private=float(cfg["lambda_private_prediction"]))
        self.cross_loss = CrossModalJEPALoss()
        self.sp_loss = SharedPrivateSeparationLoss()
        self.delay_loss = DelayConsistencyLoss()
        self.missing_loss = MissingModalityLoss()
        self.total_loss = TotalLoss(LossWeights.from_config(cfg.get("loss_weights")))
        self.mask_gen = TokenMaskGenerator(MaskConfig(**cfg.get("mask", {})) if cfg.get("mask") else MaskConfig())

        # Alternative intra objectives (SSL-swap ablation). Created only for the
        # selected mode, so `ijepa` (default) checkpoints get no extra parameters.
        if self.intra_objective == "mae":                # raw-patch reconstruction head/modality
            ch = cfg.get("channels", {"ecg": 12, "ppg": 1, "pcg": 1})
            ps = cfg.get("patch_sizes", {})
            self.recon_head = nn.ModuleDict({
                m: nn.Linear(d, int(ps.get(m, 1)) * int(ch.get(m, 1))) for m in MODALITIES
            })
        elif self.intra_objective == "contrastive":      # InfoNCE projection + temperature
            self.contrastive_proj = nn.Sequential(
                nn.Linear(self.shared_dim, self.shared_dim), nn.GELU(),
                nn.Linear(self.shared_dim, 128))
            self.contrastive_scale = nn.Parameter(torch.tensor(2.6593))   # log(1/0.07)
        elif self.intra_objective == "simclr":           # SimCLR NT-Xent projection
            self.simclr_proj = nn.Sequential(
                nn.Linear(self.shared_dim, self.shared_dim), nn.GELU(),
                nn.Linear(self.shared_dim, 128))
        elif self.intra_objective == "byol":             # BYOL online projector + predictor
            self.byol_proj = nn.Sequential(
                nn.Linear(self.shared_dim, self.shared_dim), nn.GELU(),
                nn.Linear(self.shared_dim, 128))
            self.byol_pred = nn.Sequential(
                nn.Linear(128, 128), nn.GELU(), nn.Linear(128, 128))
        elif self.intra_objective == "barlowtwins":      # Barlow Twins projector
            self.barlow_proj = nn.Sequential(
                nn.Linear(self.shared_dim, self.shared_dim), nn.GELU(),
                nn.Linear(self.shared_dim, 256))

    @torch.no_grad()
    def update_target(self, step: int) -> float:
        m = self.momentum.value(step)
        self.target.update(self.core, m)
        return m

    def _present(self, batch: MultimodalBatch) -> List[str]:
        present = batch.present_modalities()
        if not present:
            raise ValueError("CardioStateJEPA received a batch with no available modalities")
        return present

    def _encode_modality(
        self, batch: MultimodalBatch, m: str, mask_cfg: Optional[MaskConfig], step_seed: Optional[int]
    ) -> dict:
        signal = batch.signals[m]
        fs = float(batch.sampling_rates[m])
        tokens, ts = self.core.tokenize(signal, m, fs)
        b, n, _ = tokens.shape
        avail = batch.available[m].to(tokens.device)
        masked = torch.zeros(b, n, dtype=torch.bool, device=tokens.device)
        intra_ijepa = None

        clean_sig = (batch.metadata or {}).get("clean_signals", {}).get(m)
        tgt_tokens = (self.core.tokenize(clean_sig.to(tokens.device), m, fs)[0]
                      if clean_sig is not None else tokens)
        with torch.no_grad():
            H_tgt = self.target.module.encode(tgt_tokens)
            shared_tgt = self.target.module.projector.project_shared(H_tgt)
            private_tgt = self.target.module.projector.project_private(H_tgt, m)

        if self.intra_objective == "ijepa":
            H_online = self.core.encode(tokens)
            if mask_cfg is not None:
                g = torch.Generator(device="cpu")
                if step_seed is not None:
                    g.manual_seed(int(step_seed) * 7919 + MODALITIES.index(m))
                mode = self.ijepa_cfg["mask_mode"]
                if mode == "mixed":
                    # per-batch pick random-multiblock / beat / long-block by mix_probs
                    p = torch.tensor(self.ijepa_cfg["mix_probs"], dtype=torch.float32)
                    mode = ["multiblock", "beat", "long"][int(torch.multinomial(p, 1, generator=g).item())]
                if mode == "multiblock":
                    ctx_idx, tgt_idx = sample_multiblock(
                        n, b, device=tokens.device, generator=g,
                        n_target_blocks=self.ijepa_cfg["n_target_blocks"],
                        target_scale=self.ijepa_cfg["target_scale"])
                elif mode == "beat":
                    beats = self._beat_token_idx(batch, m, n, fs)
                    ctx_idx, tgt_idx = sample_beat_blocks(
                        beats, n, b, device=tokens.device, generator=g,
                        mask_ratio_range=self.ijepa_cfg["beat_mask_ratio"])
                elif mode == "long":                     # one large contiguous block
                    ctx_idx, tgt_idx = sample_multiblock(
                        n, b, device=tokens.device, generator=g,
                        n_target_blocks=1, target_scale=(0.5, 0.7))
                else:
                    ctx_idx, tgt_idx = sample_context_target(
                        n, b, device=tokens.device, generator=g,
                        mask_ratio_range=self.ijepa_cfg["mask_ratio_range"])
                z_ctx = self.core.encoder(_gather(tokens, ctx_idx))
                pred = self.ijepa.predict(z_ctx, ctx_idx, tgt_idx)
                target = _gather(H_tgt, tgt_idx).detach()
                av = avail.float().view(b, 1, 1)
                denom = av.expand_as(pred).sum().clamp_min(1.0)
                intra_ijepa = (F.l1_loss(pred, target, reduction="none") * av).sum() / denom
                masked.scatter_(1, tgt_idx, True)
                masked = masked & avail[:, None]
        else:
            if mask_cfg is not None:
                beats = self._beat_token_idx(batch, m, n, fs)
                masked = self.mask_gen.generate(n, b, device=tokens.device, beats=beats, step_seed=step_seed)
            masked = masked & avail[:, None]
            h_in = torch.where(masked[..., None], self.mask_token.to(tokens.dtype), tokens)
            H_online = self.core.encode(h_in)

        raw_patches = None
        if self.intra_objective == "mae":                # patchify raw signal -> (b, n, C*ps)
            ps = self.core.stems.stems[m].patch_size
            C = signal.shape[1]
            sig = signal[:, :, : n * ps]
            raw_patches = sig.reshape(b, C, n, ps).permute(0, 2, 1, 3).reshape(b, n, C * ps)

        shared_online = self.core.projector.project_shared(H_online)
        private_online = self.core.projector.project_private(H_online, m)
        return {
            "tokens": tokens, "timestamps": ts, "available": avail, "masked": masked,
            "H_online": H_online, "shared_online": shared_online, "private_online": private_online,
            "shared_tgt": shared_tgt, "private_tgt": private_tgt, "intra_ijepa": intra_ijepa,
            "raw_patches": raw_patches,
        }

    def _beat_token_idx(self, batch: MultimodalBatch, m: str, n_tokens: int, fs: float):
        akey = {"ecg": "r_peaks_sec", "ppg": "ppg_upstrokes_sec", "pcg": "s1_times_sec"}[m]
        anchors = batch.anchors.get(akey)
        if not anchors:
            return None
        ps = self.core.stems.stems[m].patch_size
        out = []
        for row in anchors:
            out.append([int(round(t * fs / ps)) for t in row if 0 <= t * fs / ps < n_tokens])
        return out

    def forward(
        self,
        batch: MultimodalBatch,
        mask_config: Optional[MaskConfig] = None,
        return_embeddings: bool = False,
        compute_loss: bool = True,
        step: int = 0,
    ) -> CardioStateOutput:
        present = self._present(batch)
        device = batch.available[present[0]].device
        mask_cfg = mask_config if mask_config is not None else (MaskConfig() if compute_loss else None)

        enc: Dict[str, dict] = {}
        for m in present:
            enc[m] = self._encode_modality(batch, m, mask_cfg, step_seed=step)

        raw: Dict[str, torch.Tensor] = {}
        diagnostics: Dict[str, torch.Tensor] = {}
        delay_estimates: Dict[Tuple[str, str], torch.Tensor] = {}

        if compute_loss:
            intra_terms = []
            for m in present:
                e = enc[m]
                if self.intra_objective == "ijepa":
                    if e.get("intra_ijepa") is not None:
                        intra_terms.append(e["intra_ijepa"])
                elif self.intra_objective == "mae":               # raw masked-patch reconstruction
                    from ..losses.reconstruction import masked_recon_loss
                    recon = self.recon_head[m](e["H_online"])
                    intra_terms.append(masked_recon_loss(recon, e["raw_patches"], e["masked"]))
                elif self.intra_objective == "contrastive":       # InfoNCE: masked view vs full view
                    from ..losses.contrastive import info_nce
                    za = self.contrastive_proj(e["shared_online"].mean(1))
                    zb = self.contrastive_proj(e["shared_tgt"].mean(1))
                    intra_terms.append(info_nce(za, zb, self.contrastive_scale))
                elif self.intra_objective == "simclr":             # SimCLR NT-Xent (masked vs full view)
                    from ..losses.ssl_baselines import nt_xent
                    za = self.simclr_proj(e["shared_online"].mean(1))
                    zb = self.simclr_proj(e["shared_tgt"].mean(1))
                    intra_terms.append(nt_xent(za, zb))
                elif self.intra_objective == "byol":               # BYOL: predict EMA target, no negatives
                    from ..losses.ssl_baselines import byol_loss
                    online = self.byol_pred(self.byol_proj(e["shared_online"].mean(1)))
                    target = self.byol_proj(e["shared_tgt"].mean(1))
                    intra_terms.append(byol_loss(online, target))
                elif self.intra_objective == "barlowtwins":        # Barlow Twins redundancy reduction
                    from ..losses.ssl_baselines import barlow_twins_loss
                    za = self.barlow_proj(e["shared_online"].mean(1))
                    zb = self.barlow_proj(e["shared_tgt"].mean(1))
                    intra_terms.append(barlow_twins_loss(za, zb))
                else:
                    pred = self.predictor(e["H_online"], m, predict_private=True)
                    out = self.intra_loss(
                        pred["shared"], e["shared_tgt"], e["masked"],
                        pred.get("private"), e["private_tgt"],
                    )
                    intra_terms.append(out["intra"])
            if intra_terms:
                raw["intra"] = torch.stack(intra_terms).mean()

        cross_terms = []
        for m in present:
            for n in present:
                if m == n:
                    continue
                if not self._pair_available(batch, m, n):
                    continue
                em, en = enc[m], enc[n]
                align = self.aligner(
                    em["shared_online"], em["timestamps"],
                    en["shared_tgt"], en["timestamps"],
                    valid_m=em["available"], valid_n=en["available"],
                )
                delay_estimates[(m, n)] = align.delay
                if compute_loss:
                    pred = self.predictor(em["H_online"], m, delay=align.delay, predict_private=False)
                    co = self.cross_loss(pred["shared"], align.aligned_target, em["masked"], align.confidence)
                    cross_terms.append(co["cross"])
            diagnostics[f"delay_mean_{m}"] = (
                torch.stack([d.mean() for (a, _b), d in delay_estimates.items() if a == m]).mean()
                if any(a == m for (a, _b) in delay_estimates) else torch.zeros((), device=device)
            )
        if compute_loss and cross_terms:
            raw["cross"] = torch.stack(cross_terms).mean()

        if compute_loss:
            self._state_and_separation(present, enc, batch, raw, diagnostics)
            if delay_estimates:
                dl = self.delay_loss(delay_estimates)
                raw["delay"] = dl["delay"]
                diagnostics.update({k: v.detach() for k, v in dl.items()})
                if self.supervise_delay:
                    from ..losses.delay_supervised import supervised_delay_loss
                    sup = supervised_delay_loss(
                        delay_estimates, batch.anchors, batch.batch_size,
                        huber_delta=self.sup_huber_delta, device=device)
                    if sup is not None:
                        raw["delay_sup"] = sup["delay_sup"]
                        diagnostics["delay_sup_n"] = sup["n"].detach()
            self._phase_term(present, enc, batch, raw)
            self._anchor_aux_term(present, enc, batch, raw)
            self._missing_term(present, enc, batch, raw, diagnostics)

        canonical, pooled = self._canonical(present, enc, batch)

        total = None
        losses: Dict[str, torch.Tensor] = {}
        if compute_loss:
            total, logs = self.total_loss(raw, step=step)
            losses = {k: v for k, v in raw.items()}
            diagnostics.update({k: torch.tensor(v) for k, v in logs.items()})

        shared_tokens = {m: enc[m]["shared_online"] for m in present} if return_embeddings or compute_loss else {}
        private_tokens = {m: enc[m]["private_online"] for m in present} if return_embeddings or compute_loss else {}
        encoder_tokens = {m: enc[m]["H_online"] for m in present} if return_embeddings else None
        target_shared = {m: enc[m]["shared_tgt"] for m in present}
        target_private = {m: enc[m]["private_tgt"] for m in present}
        masks = {m: enc[m]["masked"] for m in present}

        return CardioStateOutput(
            loss=total,
            losses=losses,
            shared_tokens=shared_tokens,
            private_tokens=private_tokens,
            target_shared_tokens=target_shared,
            target_private_tokens=target_private,
            canonical_tokens=canonical,
            canonical_pooled=pooled,
            delay_estimates=delay_estimates,
            alignment_matrices=None,
            masks=masks,
            diagnostics=diagnostics,
            encoder_tokens=encoder_tokens,
        )

    def _pair_available(self, batch: MultimodalBatch, m: str, n: str) -> bool:
        return bool((batch.available[m] & batch.available[n]).any())

    def _pooled_shared(self, e: dict) -> torch.Tensor:
        return e["shared_online"].mean(dim=1)

    @staticmethod
    def _var_cov(z: torch.Tensor):
        z = z.float()
        if z.shape[0] < 2:
            return z.new_zeros(()), z.new_zeros(())
        std = torch.sqrt(z.var(dim=0) + 1e-4)
        std_loss = torch.relu(1.0 - std).mean()
        zc = z - z.mean(dim=0, keepdim=True)
        cov = (zc.T @ zc) / (z.shape[0] - 1)
        d = z.shape[1]
        off = cov - torch.diag(torch.diag(cov))
        cov_loss = off.pow(2).sum() / d
        return std_loss, cov_loss

    def _state_and_separation(self, present, enc, batch, raw, diagnostics) -> None:
        from ..losses.vicreg import VICRegLoss

        if not hasattr(self, "_vicreg"):
            vc = self.cfg.get("state_vicreg", {})
            self._vicreg = VICRegLoss(
                sim_w=float(vc.get("sim_w", 25.0)),
                std_w=float(vc.get("std_w", 5.0)),
                cov_w=float(vc.get("cov_w", 1.0)),
            )
        state_terms = []
        for i, m in enumerate(present):
            for n in present[i + 1 :]:
                if not self._pair_available(batch, m, n):
                    continue
                zt, _ = self._vicreg(self._pooled_shared(enc[m]), self._pooled_shared(enc[n]))
                state_terms.append(zt)
        if state_terms:
            raw["state"] = torch.stack(state_terms).mean()

        shared_flat, private_flat, mod_labels = [], [], []
        pooled_private, pooled_shared, pooled_labels = [], [], []
        for mi, m in enumerate(present):
            e = enc[m]
            s = e["shared_online"].reshape(-1, self.shared_dim)
            p = e["private_online"].reshape(-1, self.private_dim)
            shared_flat.append(s)
            private_flat.append(p)
            pooled_private.append(e["private_online"].mean(1))
            pooled_shared.append(e["shared_online"].mean(1))
            pooled_labels.append(torch.full((e["private_online"].shape[0],), mi, device=s.device, dtype=torch.long))
        if shared_flat:
            zs_all = torch.cat(shared_flat, 0)
            zp_all = torch.cat(private_flat, 0)
            orth = orthogonality(zs_all, zp_all)
            raw["orth"] = orth
            diagnostics["orth"] = orth.detach()
            s_std, s_cov = self._var_cov(zs_all)
            p_std, p_cov = self._var_cov(zp_all)
            raw["vc_std"] = s_std + p_std
            raw["vc_cov"] = s_cov + p_cov
            diagnostics["shared_std"] = (1.0 - s_std).detach()
            if self.use_private_mod and len(present) >= 1:
                z = torch.cat(pooled_private, 0)
                y = torch.cat(pooled_labels, 0)
                raw["private_modality"] = nn.functional.cross_entropy(self.private_mod_clf(z), y)
            if self.use_shared_adv and len(present) >= 2:
                z = torch.cat(pooled_shared, 0)
                y = torch.cat(pooled_labels, 0)
                raw["shared_adversarial"] = nn.functional.cross_entropy(self.shared_adv_clf(z), y)

    def _phase_term(self, present, enc, batch, raw) -> None:
        if not self.use_phase:
            return
        true_phase = batch.labels.get("true_phase")
        terms = []
        for m in present:
            e = enc[m]
            sincos = self.phase_head(e["shared_online"])
            n = sincos.shape[1]
            if true_phase is not None:
                ps = self.core.stems.stems[m].patch_size
                idx = (torch.arange(n, device=sincos.device) * ps).clamp(max=true_phase.shape[1] - 1)
                tgt = true_phase[:, idx]
                terms.append(self.phase_loss(sincos, tgt)["phase"])
            else:
                fs = float(batch.sampling_rates.get(m, 0.0))
                idxs = self._beat_token_idx(batch, m, n, fs)
                if idxs is None:
                    continue
                tgt_rad, conf = self._anchor_phase_target(idxs, n, sincos.device)
                if bool(conf.any()):
                    terms.append(self.phase_loss(sincos, tgt_rad, conf)["phase"])
        if terms:
            raw["phase"] = torch.stack(terms).mean()

    @staticmethod
    def _anchor_phase_target(idxs, n, device):
        b_n = len(idxs)
        tgt = torch.zeros(b_n, n, device=device)
        conf = torch.zeros(b_n, n, device=device)
        pos = torch.arange(n, device=device).float()
        for b in range(b_n):
            bi = sorted(set(int(x) for x in idxs[b]))
            if len(bi) < 2:
                continue
            bt = torch.tensor(bi, device=device, dtype=torch.float)
            k = bt.numel()
            ri = torch.searchsorted(bt, pos, right=True)
            valid = (ri >= 1) & (ri <= k - 1)
            lo = bt[(ri - 1).clamp(0, k - 1)]
            hi = bt[ri.clamp(0, k - 1)]
            frac = ((pos - lo) / (hi - lo).clamp_min(1e-6)).clamp(0.0, 1.0)
            tgt[b] = 6.283185307179586 * frac
            conf[b] = valid.float()
        return tgt, conf

    def _anchor_aux_term(self, present, enc, batch, raw) -> None:
        if not self.use_anchor_aux:
            return
        beat_terms, iv_terms = [], []
        for m in present:
            z = enc[m]["shared_online"]
            B, N, _ = z.shape
            fs = float(batch.sampling_rates.get(m, 0.0))
            idxs = self._beat_token_idx(batch, m, N, fs)
            if idxs is None:
                continue
            ps = self.core.stems.stems[m].patch_size
            sigma = max(1.0, self.beat_sigma_sec * fs / ps)
            dev = z.device
            pos = torch.arange(N, device=dev).float()
            beat_tgt = torch.zeros(B, N, device=dev)
            has = torch.zeros(B, dtype=torch.bool, device=dev)
            iv_tgt = torch.zeros(B, device=dev)
            iv_ok = torch.zeros(B, dtype=torch.bool, device=dev)
            for b in range(B):
                bi = sorted(set(int(x) for x in idxs[b]))
                if bi:
                    has[b] = True
                    bt = torch.tensor(bi, device=dev, dtype=torch.float)
                    beat_tgt[b] = torch.exp(-((pos[None, :] - bt[:, None]) ** 2) / (2 * sigma * sigma)).amax(0)
                if len(bi) >= 2:
                    d = torch.tensor(bi, dtype=torch.float)
                    iv_tgt[b] = float(torch.median(d[1:] - d[:-1])) / N
                    iv_ok[b] = True
            if bool(has.any()):
                logit = self.beat_head(z).squeeze(-1)
                beat_terms.append(nn.functional.binary_cross_entropy_with_logits(
                    logit[has], beat_tgt[has]))
            if bool(iv_ok.any()):
                pred = self.interval_head(z.mean(1)).squeeze(-1)
                iv_terms.append(nn.functional.mse_loss(pred[iv_ok], iv_tgt[iv_ok]))
        if beat_terms:
            raw["beat"] = torch.stack(beat_terms).mean()
        if iv_terms:
            raw["interval"] = torch.stack(iv_terms).mean()

    def _missing_term(self, present, enc, batch, raw, diagnostics) -> None:
        if len(present) < 2:
            return
        canonical, pooled, _w = self._aggregate(present, enc, batch)
        import itertools

        subsets = []
        for r in range(1, len(present)):
            for sub in itertools.combinations(present, r):
                _c, p_sub, _ = self._aggregate(list(sub), enc, batch)
                subsets.append(p_sub)
        out = self.missing_loss(pooled, subsets)
        raw["missing_modality"] = out["missing_modality"]
        diagnostics["missing_subsets"] = out["missing_subsets"]

    def _nearest_to_ref(self, shared, ts, ref_ts):
        dt = (ts[:, None, :] - ref_ts[:, :, None]).abs()
        idx = dt.argmin(dim=-1)
        return torch.gather(shared, 1, idx[..., None].expand(-1, -1, shared.shape[-1]))

    def _aggregate(self, mods, enc, batch):
        ref = mods[0]
        ref_ts = enc[ref]["timestamps"]
        aligned = {}
        weights = {}
        avail = {}
        for m in mods:
            aligned[m] = (
                enc[m]["shared_online"] if m == ref
                else self._nearest_to_ref(enc[m]["shared_online"], enc[m]["timestamps"], ref_ts)
            )
            weights[m] = enc[m]["available"].float()[:, None].expand(-1, ref_ts.shape[1])
            avail[m] = enc[m]["available"]
        return self.aggregator(aligned, weights, avail)

    def _canonical(self, present, enc, batch):
        try:
            canonical, pooled, _ = self._aggregate(present, enc, batch)
            return canonical, pooled
        except Exception:
            return None, None

    @staticmethod
    def _pool(tok: torch.Tensor, pooling: str) -> torch.Tensor:
        if pooling == "mean":
            return tok.mean(dim=1)
        if pooling == "max":
            return tok.amax(dim=1)
        if pooling == "last":
            return tok[:, -1]
        if pooling == "mean_max":
            return torch.cat([tok.mean(dim=1), tok.amax(dim=1)], dim=-1)
        return tok.mean(dim=1)

    @torch.no_grad()
    def extract_features(
        self, batch: MultimodalBatch, pooling: str = "mean"
    ) -> Dict[str, torch.Tensor]:
        self.eval()
        out = self.forward(batch, mask_config=None, return_embeddings=True, compute_loss=False)
        feats: Dict[str, torch.Tensor] = {}
        if out.canonical_pooled is not None:
            feats["canonical"] = out.canonical_pooled
        present = list(out.shared_tokens.keys())
        for m in present:
            feats[f"shared_{m}"] = self._pool(out.shared_tokens[m], pooling)
            feats[f"private_{m}"] = self._pool(out.private_tokens[m], pooling)
            feats[f"concat_{m}"] = torch.cat([feats[f"shared_{m}"], feats[f"private_{m}"]], dim=-1)
            if out.encoder_tokens is not None and m in out.encoder_tokens:
                feats[f"encoder_{m}"] = self._pool(out.encoder_tokens[m], pooling)
        if present:
            m0 = present[0]
            for base in ("encoder", "shared", "private", "concat"):
                if f"{base}_{m0}" in feats:
                    feats[base] = feats[f"{base}_{m0}"]
        return feats
