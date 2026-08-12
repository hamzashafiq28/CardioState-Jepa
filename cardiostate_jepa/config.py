
from __future__ import annotations

import copy
from pathlib import Path
from typing import Optional

import yaml

_KNOWN_TOP_LEVEL = {
    "model", "model_config", "data", "training", "stage", "enabled_modalities",
    "loss_weights", "mask", "eval", "protocol", "seed", "device", "notes", "name",
}


def deep_merge(base: dict, override: Optional[dict]) -> dict:
    out = copy.deepcopy(base)
    if not override:
        return out
    for k, v in override.items():
        if isinstance(v, dict) and isinstance(out.get(k), dict):
            out[k] = deep_merge(out[k], v)
        else:
            out[k] = v
    return out


def load_yaml(path: str | Path) -> dict:
    with open(path) as f:
        return yaml.safe_load(f) or {}


def load_config(path: str | Path, *, strict: bool = False) -> dict:
    path = Path(path)
    cfg = load_yaml(path)
    if "model_config" in cfg:
        model_path = (path.parent / cfg["model_config"]).resolve()
        if not model_path.exists():
            model_path = Path(cfg["model_config"])
        model_block = load_yaml(model_path)
        cfg["model"] = deep_merge(model_block, cfg.get("model"))
    if strict:
        unknown = set(cfg) - _KNOWN_TOP_LEVEL
        if unknown:
            raise ValueError(f"unknown top-level config keys: {sorted(unknown)}")
    return cfg
