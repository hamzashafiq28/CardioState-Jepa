
from __future__ import annotations

from pathlib import Path
from typing import Optional

import torch

from ..config import load_config
from ..models import CardioStateJEPA
from ..training import load_checkpoint

_BASE = Path(__file__).resolve().parents[1] / "configs" / "model" / "cardiostate_base.yaml"


def load_model_for_eval(checkpoint: str, model_config: Optional[str] = None, use_ema: bool = False) -> CardioStateJEPA:
    state = torch.load(checkpoint, map_location="cpu", weights_only=False)
    cfg = None
    if model_config:
        cfg = load_config(model_config).get("model") or load_config(model_config)
    if cfg is None:
        cfg = (state.get("config") or {}).get("model")
    if cfg is None and _BASE.exists():
        cfg = load_config(str(_BASE))
        print(f"[eval] checkpoint has no model config; falling back to {_BASE.name}")
    model = CardioStateJEPA(cfg)
    load_checkpoint(checkpoint, model=model, strict=False, restore_rng=False)
    if use_ema:
        model.core.load_state_dict(model.target.module.state_dict())
    model.eval()
    return model
