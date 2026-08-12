
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Dict, List, Optional

import numpy as np
import torch

from ..data.schemas import MultimodalBatch


def _hash(obj) -> str:
    return hashlib.sha1(json.dumps(obj, sort_keys=True, default=str).encode()).hexdigest()[:16]


def fingerprint(checkpoint: Optional[str], model_cfg: dict, split_id: str, pooling: str) -> str:
    ck = "none"
    if checkpoint and Path(checkpoint).exists():
        h = hashlib.sha1()
        with open(checkpoint, "rb") as f:
            for chunk in iter(lambda: f.read(1 << 20), b""):
                h.update(chunk)
        ck = h.hexdigest()[:16]
    return _hash({"ckpt": ck, "cfg": model_cfg, "split": split_id, "pool": pooling})


@torch.no_grad()
def extract_features(
    model: torch.nn.Module,
    loader,
    *,
    device: str = "cpu",
    feature_key: str = "canonical",
    label_key: Optional[str] = None,
    cache_dir: Optional[str] = None,
    fp: Optional[str] = None,
    pooling: str = "mean",
) -> Dict[str, np.ndarray]:
    if cache_dir and fp:
        cache_path = Path(cache_dir) / f"feat_{feature_key}_{fp}.npz"
        if cache_path.exists():
            data = np.load(cache_path, allow_pickle=True)
            return {k: data[k] for k in data.files}

    model.eval().to(device)
    feats: List[np.ndarray] = []
    labels: List[np.ndarray] = []
    subjects: List[str] = []
    have_labels = True
    for batch in loader:
        batch = batch.to(device) if isinstance(batch, MultimodalBatch) else batch
        fdict = model.extract_features(batch, pooling=pooling)
        if feature_key not in fdict:
            feature_key = next(iter(fdict))
        feats.append(fdict[feature_key].cpu().numpy())
        subjects.extend(batch.subject_id)
        if label_key and label_key in batch.labels:
            labels.append(np.asarray(batch.labels[label_key].cpu().numpy()))
        else:
            have_labels = False
    out = {
        "features": np.concatenate(feats, axis=0),
        "subjects": np.asarray(subjects),
        "labels": np.concatenate(labels, axis=0) if (have_labels and labels) else None,
    }
    if cache_dir and fp:
        Path(cache_dir).mkdir(parents=True, exist_ok=True)
        np.savez(Path(cache_dir) / f"feat_{feature_key}_{fp}.npz", **{k: v for k, v in out.items() if v is not None})
    return out
