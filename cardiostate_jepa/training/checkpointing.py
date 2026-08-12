
from __future__ import annotations

from pathlib import Path
from typing import Dict, Optional

import numpy as np
import torch


def save_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[object] = None,
    step: int = 0,
    epoch: int = 0,
    config: Optional[dict] = None,
    extra: Optional[dict] = None,
) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict() if optimizer is not None else None,
        "scaler": scaler.state_dict() if scaler is not None and hasattr(scaler, "state_dict") else None,
        "step": int(step),
        "epoch": int(epoch),
        "config": config,
        "rng": {
            "torch": torch.get_rng_state(),
            "numpy": np.random.get_state(),
            "cuda": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        },
        "extra": extra or {},
    }
    torch.save(state, path)


def load_checkpoint(
    path: str | Path,
    *,
    model: torch.nn.Module,
    optimizer: Optional[torch.optim.Optimizer] = None,
    scaler: Optional[object] = None,
    map_location: str = "cpu",
    strict: bool = True,
    restore_rng: bool = True,
) -> Dict:
    state = torch.load(path, map_location=map_location, weights_only=False)
    model.load_state_dict(state["model"], strict=strict)
    if optimizer is not None and state.get("optimizer") is not None:
        optimizer.load_state_dict(state["optimizer"])
    if scaler is not None and state.get("scaler") is not None and hasattr(scaler, "load_state_dict"):
        scaler.load_state_dict(state["scaler"])
    if restore_rng and state.get("rng"):
        try:
            torch.set_rng_state(state["rng"]["torch"])
            np.random.set_state(state["rng"]["numpy"])
            if state["rng"].get("cuda") is not None and torch.cuda.is_available():
                torch.cuda.set_rng_state_all(state["rng"]["cuda"])
        except Exception:
            pass
    return {"step": state.get("step", 0), "epoch": state.get("epoch", 0), "config": state.get("config")}
