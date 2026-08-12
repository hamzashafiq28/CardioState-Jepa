
from typing import Iterable, Optional

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F
from scipy.signal import find_peaks

from .anchors import detect_anchors



def _detect_rpeaks_1d(lead_ii: np.ndarray, fs: int) -> np.ndarray:
    if lead_ii.size == 0 or not np.isfinite(lead_ii).any():
        return np.zeros((0,), dtype=np.int64)
    prom = 0.3 * (np.nanmax(lead_ii) - np.nanmin(lead_ii) + 1e-8)
    peaks, _ = find_peaks(
        lead_ii,
        distance=max(1, int(0.4 * fs)),
        prominence=prom,
    )
    return peaks.astype(np.int64)


def _anchor_lead_idx(n_channels: int, modality: str,
                     lead_idx: Optional[int]) -> int:
    if lead_idx is None:
        return 1 if (modality == "ecg" and n_channels > 1) else 0
    return lead_idx if n_channels > lead_idx else 0


def _anchors_quality_ok(
    peaks: np.ndarray,
    fs: int,
    min_anchors: int = 2,
    hr_lo_bpm: float = 25.0,
    hr_hi_bpm: float = 230.0,
) -> bool:
    if peaks.size < min_anchors:
        return False
    dt = np.diff(peaks) / float(fs)
    if dt.size == 0:
        return False
    bpm = 60.0 / max(float(np.median(dt)), 1e-6)
    return hr_lo_bpm <= bpm <= hr_hi_bpm


def compute_anchors_batch(
    signals: torch.Tensor,
    fs: int = 500,
    anchor_names: Iterable[str] = ("hr", "rr_mean", "hrv"),
    modality: str = "ecg",
    lead_idx: Optional[int] = None,
) -> dict:
    names = list(anchor_names)
    B = signals.shape[0]
    sig_cpu = signals.detach().cpu().numpy()
    li = _anchor_lead_idx(sig_cpu.shape[1], modality, lead_idx)

    out = {f"{n}_value": np.full(B, np.nan, dtype=np.float32) for n in names}
    out_mask = {f"{n}_mask": np.zeros(B, dtype=bool) for n in names}
    count = 0
    for b in range(B):
        sig = sig_cpu[b, li]
        peaks = detect_anchors(sig, fs=fs, modality=modality)
        if not _anchors_quality_ok(peaks, fs):
            continue
        count += 1
        rr_samples = np.diff(peaks)
        rr_seconds = rr_samples / fs
        rr_mean = float(rr_seconds.mean())
        hr_bpm = 60.0 / max(rr_mean, 1e-6)
        hrv_sdnn_ms = float(np.std(rr_seconds * 1000.0))

        if "hr" in names:
            out["hr_value"][b] = hr_bpm
            out_mask["hr_mask"][b] = True
        if "rr_mean" in names:
            out["rr_mean_value"][b] = rr_mean
            out_mask["rr_mean_mask"][b] = True
        if "hrv" in names:
            out["hrv_value"][b] = hrv_sdnn_ms
            out_mask["hrv_mask"][b] = True

    result = {}
    for n in names:
        result[f"{n}_value"] = torch.from_numpy(out[f"{n}_value"])
        result[f"{n}_mask"] = torch.from_numpy(out_mask[f"{n}_mask"])
    result["count"] = count
    return result



_ANCHOR_STATS = {
    "hr":      {"mean":  75.0, "std": 18.0},
    "rr_mean": {"mean":   0.85, "std":  0.20},
    "hrv":     {"mean":  45.0, "std": 30.0},
}


class AnchorHeads(nn.Module):

    def __init__(self, embed_dim: int, anchor_names: Iterable[str] = ("hr", "rr_mean", "hrv")):
        super().__init__()
        self.anchor_names = list(anchor_names)
        self.heads = nn.ModuleDict({
            name: nn.Linear(embed_dim, 1) for name in self.anchor_names
        })
        for h in self.heads.values():
            nn.init.trunc_normal_(h.weight, std=0.02)
            nn.init.zeros_(h.bias)

    def forward(self, emb: torch.Tensor) -> dict:
        return {name: head(emb).squeeze(-1) for name, head in self.heads.items()}


def anchor_loss(
    predictions: dict,
    anchors: dict,
    weights: Optional[dict] = None,
) -> tuple[torch.Tensor, dict]:
    device = next(iter(predictions.values())).device
    total = torch.zeros((), device=device)
    n_anchors = 0
    per_anchor = {}
    for name, pred in predictions.items():
        value = anchors[f"{name}_value"].to(device, non_blocking=True)
        mask = anchors[f"{name}_mask"].to(device, non_blocking=True)
        if not mask.any():
            per_anchor[name] = torch.tensor(0.0, device=device)
            continue
        stats = _ANCHOR_STATS.get(name, {"mean": 0.0, "std": 1.0})
        mean = float(stats["mean"])
        value_safe = torch.where(mask, value, value.new_full((), mean))
        target_z = (value_safe - mean) / max(stats["std"], 1e-6)
        diff = (pred - target_z) ** 2
        diff = diff * mask.float()
        loss_n = diff.sum() / mask.float().sum().clamp(min=1.0)
        w = (weights or {}).get(name, 1.0)
        total = total + w * loss_n
        per_anchor[name] = loss_n.detach()
        n_anchors += 1
    if n_anchors > 0:
        total = total / n_anchors
    return total, per_anchor



def beat_consistency_loss(
    beat_tokens: torch.Tensor,
    beat_mask: torch.Tensor,
    eps: float = 1e-6,
) -> torch.Tensor:
    if beat_tokens.dim() != 3:
        beat_tokens = beat_tokens.unsqueeze(1)
        beat_mask = torch.ones(
            beat_tokens.shape[:2], dtype=torch.bool, device=beat_tokens.device
        )

    B, K, D = beat_tokens.shape
    m = beat_mask.float().unsqueeze(-1)
    counts = m.sum(dim=1).clamp(min=1.0)

    sample_mean = (beat_tokens * m).sum(dim=1) / counts
    centred = (beat_tokens - sample_mean.unsqueeze(1)) * m
    var_within = (centred ** 2).sum(dim=1) / counts

    global_mean = sample_mean.mean(dim=0, keepdim=True)
    var_across = ((sample_mean - global_mean) ** 2).mean(dim=0)

    return (var_within.mean(dim=0) / (var_across + eps)).mean()



class PhasePredictionHead(nn.Module):

    def __init__(self, embed_dim: int):
        super().__init__()
        self.head = nn.Linear(embed_dim, 2)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(tokens)


def compute_phase_targets_batch(
    signals: torch.Tensor,
    n_patches: int,
    fs: int = 500,
    lead_idx: Optional[int] = 1,
    modality: str = "ecg",
) -> tuple[torch.Tensor, torch.Tensor]:
    B, _, T = signals.shape
    patch_size = T / n_patches
    sig_cpu = signals.detach().cpu().numpy()
    li = _anchor_lead_idx(sig_cpu.shape[1], modality, lead_idx)

    targets = np.zeros((B, n_patches, 2), dtype=np.float32)
    valid = np.zeros((B, n_patches), dtype=bool)
    for b in range(B):
        peaks = detect_anchors(sig_cpu[b, li], fs=fs, modality=modality)
        if not _anchors_quality_ok(peaks, fs):
            continue
        centres = (np.arange(n_patches) + 0.5) * patch_size
        idx = np.searchsorted(peaks, centres)
        bracketed = (idx > 0) & (idx < peaks.size)
        for p in np.where(bracketed)[0]:
            r_prev = peaks[idx[p] - 1]
            r_next = peaks[idx[p]]
            span = r_next - r_prev
            if span <= 0:
                continue
            phi = (centres[p] - r_prev) / span
            two_pi_phi = 2.0 * np.pi * phi
            targets[b, p, 0] = float(np.sin(two_pi_phi))
            targets[b, p, 1] = float(np.cos(two_pi_phi))
            valid[b, p] = True
    return torch.from_numpy(targets), torch.from_numpy(valid)


def phase_prediction_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if not valid.any():
        return predictions.new_zeros(())
    targets = targets.to(predictions.device, non_blocking=True).to(predictions.dtype)
    valid = valid.to(predictions.device, non_blocking=True)
    diff = (predictions - targets) ** 2
    m = valid.unsqueeze(-1).to(predictions.dtype)
    denom = m.sum().clamp(min=1.0) * 2.0
    return (diff * m).sum() / denom



class BeatBoundaryHead(nn.Module):

    def __init__(self, embed_dim: int):
        super().__init__()
        self.head = nn.Linear(embed_dim, 1)
        nn.init.trunc_normal_(self.head.weight, std=0.02)
        nn.init.zeros_(self.head.bias)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        return self.head(tokens).squeeze(-1)


def compute_beat_targets_batch(
    signals: torch.Tensor,
    n_patches: int,
    fs: int = 500,
    lead_idx: Optional[int] = 1,
    sigma_ms: float = 80.0,
    modality: str = "ecg",
) -> tuple[torch.Tensor, torch.Tensor]:
    B, _, T = signals.shape
    patch_size = T / n_patches
    sigma = sigma_ms * fs / 1000.0
    sig_cpu = signals.detach().cpu().numpy()
    li = _anchor_lead_idx(sig_cpu.shape[1], modality, lead_idx)

    targets = np.zeros((B, n_patches), dtype=np.float32)
    valid = np.zeros((B, n_patches), dtype=bool)
    centres = (np.arange(n_patches) + 0.5) * patch_size
    for b in range(B):
        peaks = detect_anchors(sig_cpu[b, li], fs=fs, modality=modality)
        if not _anchors_quality_ok(peaks, fs):
            continue
        d2 = (centres[:, None] - peaks[None, :]) ** 2
        d2_min = d2.min(axis=1)
        targets[b] = np.exp(-d2_min / (2.0 * sigma * sigma))
        valid[b, :] = True
    return torch.from_numpy(targets), torch.from_numpy(valid)


def beat_boundary_loss(
    predictions: torch.Tensor,
    targets: torch.Tensor,
    valid: torch.Tensor,
) -> torch.Tensor:
    if not valid.any():
        return predictions.new_zeros(())
    targets = targets.to(predictions.device, non_blocking=True).to(predictions.dtype)
    valid = valid.to(predictions.device, non_blocking=True)
    diff = (predictions - targets) ** 2
    m = valid.to(predictions.dtype)
    denom = m.sum().clamp(min=1.0)
    return (diff * m).sum() / denom



def phase_consistency_loss_windowed(
    embeddings: torch.Tensor,
    token_positions: torch.Tensor,
    ecgs: torch.Tensor,
    fs: int = 500,
    phase_tol: float = 0.05,
    eps: float = 1e-6,
) -> torch.Tensor:
    B, N, D = embeddings.shape
    device = embeddings.device

    losses = []
    ecg_cpu = ecgs.detach().cpu().numpy()
    pos_cpu = token_positions.detach().cpu().numpy()
    for b in range(B):
        peaks = _detect_rpeaks_1d(ecg_cpu[b, 1], fs=fs)
        if peaks.size < 2:
            continue
        phase = np.full(N, np.nan, dtype=np.float32)
        positions = pos_cpu[b]
        for i, t in enumerate(positions):
            idx = np.searchsorted(peaks, t)
            if idx == 0 or idx >= peaks.size:
                continue
            r_prev, r_next = peaks[idx - 1], peaks[idx]
            if r_next <= r_prev:
                continue
            phase[i] = (t - r_prev) / (r_next - r_prev)
        valid = np.isfinite(phase)
        if valid.sum() < 4:
            continue
        ph = torch.from_numpy(phase[valid]).to(device)
        emb_v = embeddings[b, torch.from_numpy(np.where(valid)[0]).to(device)]
        diff = (ph.unsqueeze(0) - ph.unsqueeze(1)).abs()
        near = (diff < phase_tol) & (~torch.eye(diff.size(0), dtype=torch.bool, device=device))
        if not near.any():
            continue
        idx_a, idx_b = near.nonzero(as_tuple=True)
        e_a = F.normalize(emb_v[idx_a], dim=-1)
        e_b = F.normalize(emb_v[idx_b], dim=-1)
        loss_b = (1.0 - (e_a * e_b).sum(dim=-1)).mean()
        losses.append(loss_b)
    if not losses:
        return embeddings.new_zeros(())
    return torch.stack(losses).mean()
