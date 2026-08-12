"""Two-stage training curriculum for CardioState-JEPA (matches the paper).

Stage I  (`stage1_unimodal`)      — intra-modal masked latent prediction on unimodal
                                    ECG / PPG / PCG. Only the intra + phase terms are on;
                                    cross-modal / delay / state require paired inputs.
Stage II (`stage2_sd256_crossjepa`) — delay-aware cross-modal prediction on paired +
                                    trimodal data (warm-started from Stage I). Cross-modal
                                    JEPA is the primary aligner (cross 1.0); the cross-modal
                                    VICReg state term is a light safety net (state 0.05);
                                    the learned delay aligner is supervised toward physiology.
"""
from __future__ import annotations

from typing import Dict, List, Optional

_SINGLE = ["ecg", "ppg", "pcg"]
_PAIRED = ["paired_ecg_ppg", "paired_ecg_pcg", "paired_ppg_pcg"]
_TRI = ["tri_ecg_ppg_pcg"]

STAGE_PRESETS: Dict[str, dict] = {
    # ── Stage I: intra-modal JEPA (unimodal data only) ──────────────────────────────
    "stage1_unimodal": {
        "enabled_modalities": _SINGLE,
        "loss_weights": {
            "weights": {
                "cross": 0.0, "state": 0.0, "delay": 0.0,
                "phase": 0.1, "missing_modality": 0.0, "shared_adversarial": 0.0,
            }
        },
    },
    # ── Stage II: delay-aware cross-modal JEPA (paired + trimodal data) ──────────────
    "stage2_sd256_crossjepa": {
        "enabled_modalities": _SINGLE + _PAIRED + _TRI,
        "loss_weights": {
            "weights": {
                "intra": 1.0, "cross": 1.0, "state": 0.05, "delay": 0.10,
                "orth": 0.02, "private_modality": 0.05,
                "phase": 0.10, "beat": 0.10, "interval": 0.05,
                "missing_modality": 0.50,
            },
            "start_step": {"cross": 0, "state": 0, "delay": 0},
        },
    },
}


def stage_preset(name: str) -> dict:
    if name not in STAGE_PRESETS:
        raise KeyError(f"unknown stage {name!r}; known: {list(STAGE_PRESETS)}")
    return STAGE_PRESETS[name]


def resolve_enabled_modalities(cfg: dict, stage: Optional[str]) -> Optional[List[str]]:
    if "enabled_modalities" in cfg:
        return list(cfg["enabled_modalities"])
    if stage and stage in STAGE_PRESETS:
        return list(STAGE_PRESETS[stage]["enabled_modalities"])
    return None
