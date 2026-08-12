
from __future__ import annotations

from typing import Dict, Optional

import numpy as np
import torch

from .cross_modal_transfer import cross_modal_transfer
from .delay_recovery import evaluate_delay_recovery
from .feature_extraction import extract_features
from .linear_probe import linear_probe
from .missing_modality import evaluate_missing_modality
from .representation_diagnostics import (
    covariance_diagnostics,
    cross_covariance,
    linear_cka,
    procrustes_r2,
)

PROTOCOLS = (
    "linear_probe",
    "delay_recovery",
    "missing_modality",
    "representation_diagnostics",
    "synthetic_recovery",
    "cross_modal_transfer",
)


def run_linear_probe(model, train_loader, test_loader, *, task="classification", feature_key="canonical", label_key="label", device="cpu") -> Dict:
    tr = extract_features(model, train_loader, feature_key=feature_key, label_key=label_key, device=device)
    te = extract_features(model, test_loader, feature_key=feature_key, label_key=label_key, device=device)
    if tr["labels"] is None or te["labels"] is None:
        return {"error": "no labels available for linear probe"}
    return linear_probe(tr, te, task=task)


def run_delay_recovery(model, loader, *, device="cpu") -> Dict:
    return evaluate_delay_recovery(model, loader, device=device)


def run_missing_modality(model, loader, *, device="cpu") -> Dict:
    return evaluate_missing_modality(model, loader, device=device)


@torch.no_grad()
def run_representation_diagnostics(model, loader, *, device="cpu") -> Dict:
    model.eval().to(device)
    shared, private, mod_labels = [], [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch, compute_loss=False, return_embeddings=True)
        for mi, (m, tok) in enumerate(out.shared_tokens.items()):
            shared.append(tok.mean(1).cpu().numpy())
            private.append(out.private_tokens[m].mean(1).cpu().numpy())
            mod_labels.append(np.full(tok.shape[0], mi))
    if not shared:
        return {}
    S = np.concatenate(shared, 0)
    P = np.concatenate(private, 0)
    y = np.concatenate(mod_labels, 0)
    metrics = {f"shared_{k}": v for k, v in covariance_diagnostics(S).items()}
    metrics.update({f"private_{k}": v for k, v in covariance_diagnostics(P).items()})
    metrics["shared_private_cross_cov"] = cross_covariance(S, P)
    from .representation_diagnostics import probe_attribute

    metrics["modality_from_shared_balacc"] = probe_attribute(S, y)
    metrics["modality_from_private_balacc"] = probe_attribute(P, y)
    return metrics


@torch.no_grad()
def run_synthetic_recovery(model, loader, *, device="cpu") -> Dict:
    model.eval().to(device)
    recovered, true = [], []
    for batch in loader:
        batch = batch.to(device)
        out = model(batch, compute_loss=False, return_embeddings=True)
        if out.canonical_tokens is None:
            continue
        rec = out.canonical_tokens.mean(1).cpu().numpy()
        tgt = batch.labels.get("true_latent")
        if tgt is None:
            continue
        recovered.append(rec)
        true.append(tgt.mean(2).cpu().numpy())
    if not recovered:
        return {"error": "no synthetic ground truth"}
    R = np.concatenate(recovered, 0)
    T = np.concatenate(true, 0)
    out = {"procrustes_r2": procrustes_r2(T, R)}
    out.update(evaluate_delay_recovery(model, loader, device=device))
    return out


def run_protocol(name: str, model, loaders: Dict, **kwargs) -> Dict:
    if name == "linear_probe":
        return run_linear_probe(model, loaders["train"], loaders["test"], **kwargs)
    if name == "delay_recovery":
        return run_delay_recovery(model, loaders["test"], **kwargs)
    if name == "missing_modality":
        return run_missing_modality(model, loaders["test"], **kwargs)
    if name == "representation_diagnostics":
        return run_representation_diagnostics(model, loaders["test"], **kwargs)
    if name == "synthetic_recovery":
        return run_synthetic_recovery(model, loaders["test"], **kwargs)
    raise ValueError(f"unknown protocol {name!r}; known: {PROTOCOLS}")
