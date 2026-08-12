"""PPG feature extraction for CardioState-JEPA (frozen encoder → linear probe).

`load_ppg_fm("cardiostate", device)` returns (model, feat_fn) where feat_fn(model, x)
-> (B, D). x is a (B, 1, T) float32 tensor, z-score normalised per sample.
The checkpoint + config are read from $CSTATE_CKPT / $CSTATE_CONFIG.
"""
from __future__ import annotations

import os
from pathlib import Path
from typing import Callable, Tuple

import numpy as np
import torch


class BaselineUnavailable(RuntimeError):
    pass


def _load_cardiostate(device: str):
    ckpt = os.environ.get("CSTATE_CKPT")
    if not ckpt or not Path(ckpt).is_file():
        raise BaselineUnavailable(
            f"CardioState checkpoint not found at {ckpt!r}. Set $CSTATE_CKPT "
            "(and optionally $CSTATE_CONFIG / $CSTATE_FEATURE / $CSTATE_POOLING).")
    cfg = os.environ.get("CSTATE_CONFIG") or None
    feature = os.environ.get("CSTATE_FEATURE", "encoder")
    pooling = os.environ.get("CSTATE_POOLING", "mean")
    fs = float(os.environ.get("CSTATE_PPG_FS", "125"))
    use_ema = os.environ.get("CSTATE_USE_EMA", "0") == "1"
    from ....data.collate import to_canonical_batch
    from ....evaluation.checkpoint_model import load_model_for_eval
    model = load_model_for_eval(ckpt, cfg, use_ema=use_ema).to(device).eval()

    def feat_fn(m, x):
        items = [{"ecg": x[i]} for i in range(x.shape[0])]
        batch = to_canonical_batch(items, "ppg", {"ppg": fs}, "probe").to(x.device)
        feats = m.extract_features(batch, pooling=pooling)
        key = feature if feature in feats else ("encoder" if "encoder" in feats else next(iter(feats)))
        return feats[key]
    return model, feat_fn


_REGISTRY: dict[str, Callable[[str], Tuple[object, Callable]]] = {
    "cardiostate": _load_cardiostate,
}

PPG_BASELINES: tuple[str, ...] = tuple(_REGISTRY)


def load_ppg_fm(name: str, device: str = "cpu") -> Tuple[object, Callable]:
    key = name.lower()
    if key not in _REGISTRY:
        raise ValueError(f"unknown PPG model {name!r}; choose from {list(_REGISTRY)}")
    return _REGISTRY[key](device)


@torch.no_grad()
def extract_ppg_features(
    model, feat_fn, ds, device: str, bs: int = 64
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Iterate over a dataset and extract PPG features -> (features, labels, subjects)."""
    feats, labels, subs = [], [], []
    for start in range(0, len(ds), bs):
        chunk = list(range(start, min(start + bs, len(ds))))
        items = [ds[i] for i in chunk]
        x = torch.stack([it["ecg"].float() for it in items], 0).to(device)
        mu = x.mean(dim=-1, keepdim=True)
        sd = x.std(dim=-1, keepdim=True) + 1e-8
        x = (x - mu) / sd
        f = feat_fn(model, x)
        feats.append(f.detach().cpu().float().numpy())
        for it, i in zip(items, chunk):
            labels.append(np.asarray(torch.as_tensor(it["label"]).numpy()))
            subs.append(str(it.get("ecg_id", it.get("subject_id", i))))
    return np.concatenate(feats, 0), np.asarray(labels), np.asarray(subs)
