
from __future__ import annotations

import itertools
from typing import Dict, List

import numpy as np
import torch

from ..data.schemas import MODALITIES, MultimodalBatch


def _drop_modalities(batch: MultimodalBatch, keep: List[str]) -> MultimodalBatch:
    import copy

    b = copy.copy(batch)
    b.signals = {m: (batch.signals[m] if m in keep else None) for m in MODALITIES}
    b.available = {
        m: (batch.available[m] if m in keep else torch.zeros_like(batch.available[m]))
        for m in MODALITIES
    }
    return b


@torch.no_grad()
def evaluate_missing_modality(model, loader, *, device: str = "cpu") -> Dict[str, float]:
    model.eval().to(device)
    subsets: List[List[str]] = []
    batches = list(loader)
    present = None
    for b in batches:
        present = b.present_modalities()
        break
    if not present:
        return {}
    for r in range(1, len(present) + 1):
        subsets.extend([list(s) for s in itertools.combinations(present, r)])

    scores: Dict[str, float] = {}
    for sub in subsets:
        feats, targets = [], []
        for batch in batches:
            batch = batch.to(device)
            sb = _drop_modalities(batch, sub)
            out = model(sb, compute_loss=False, return_embeddings=True)
            if out.canonical_pooled is None:
                continue
            feats.append(out.canonical_pooled.cpu().numpy())
            tgt = batch.labels.get("true_latent")
            if tgt is not None:
                targets.append(tgt.mean(dim=(1, 2)).cpu().numpy())
        if not feats or not targets:
            continue
        X = np.concatenate(feats, 0)
        y = np.concatenate(targets, 0)
        scores["+".join(sub)] = _self_r2(X, y)

    full_key = "+".join(present)
    if full_key in scores:
        for k, v in list(scores.items()):
            scores[f"degradation_{k}"] = scores[full_key] - v
    return scores


def _self_r2(X: np.ndarray, y: np.ndarray) -> float:
    from sklearn.linear_model import Ridge
    from sklearn.model_selection import cross_val_predict

    if len(y) < 4:
        return float("nan")
    pred = cross_val_predict(Ridge(alpha=1.0), X, y, cv=min(3, len(y)))
    ss_res = np.sum((y - pred) ** 2)
    ss_tot = np.sum((y - y.mean()) ** 2)
    return float(1 - ss_res / ss_tot) if ss_tot > 0 else float("nan")
