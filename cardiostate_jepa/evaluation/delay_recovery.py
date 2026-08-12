
from __future__ import annotations

from typing import Dict, List

import numpy as np
import torch

from ..data.schemas import MultimodalBatch


@torch.no_grad()
def evaluate_delay_recovery(model, loader, *, device: str = "cpu") -> Dict[str, float]:
    model.eval().to(device)
    pred_by_pair: Dict[str, List[float]] = {}
    true_by_pair: Dict[str, List[float]] = {}
    anti_errs: List[float] = []
    trans_errs: List[float] = []

    for batch in loader:
        batch = batch.to(device) if isinstance(batch, MultimodalBatch) else batch
        out = model(batch, compute_loss=False, return_embeddings=True)
        true_delays = batch.metadata.get("true_delays", {})
        means = {pair: float(d.mean()) for pair, d in out.delay_estimates.items()}
        for (m, n), pred in means.items():
            key = f"{m}->{n}"
            pred_by_pair.setdefault(key, []).append(pred)
            if (m, n) in true_delays:
                true_by_pair.setdefault(key, []).append(float(true_delays[(m, n)].float().mean()))
            if (n, m) in means:
                anti_errs.append(abs(pred + means[(n, m)]))
        if all(k in means for k in [("ecg", "ppg"), ("ecg", "pcg"), ("pcg", "ppg")]):
            trans_errs.append(abs(means[("ecg", "ppg")] - means[("ecg", "pcg")] - means[("pcg", "ppg")]))

    out_metrics: Dict[str, float] = {}
    all_pred, all_true = [], []
    for key in pred_by_pair:
        if key in true_by_pair and true_by_pair[key]:
            p = np.asarray(pred_by_pair[key])
            t = np.asarray(true_by_pair[key])
            err = (p - t) * 1000.0
            out_metrics[f"{key}_mae_ms"] = float(np.mean(np.abs(err)))
            out_metrics[f"{key}_median_ae_ms"] = float(np.median(np.abs(err)))
            out_metrics[f"{key}_bias_ms"] = float(np.mean(err))
            all_pred.extend(p.tolist())
            all_true.extend(t.tolist())
    if all_pred:
        out_metrics["overall_mae_ms"] = float(np.mean(np.abs((np.asarray(all_pred) - np.asarray(all_true)) * 1000)))
        if len(all_pred) > 2:
            out_metrics["pearson"] = float(np.corrcoef(all_pred, all_true)[0, 1])
    if anti_errs:
        out_metrics["anti_symmetry_mae_ms"] = float(np.mean(anti_errs) * 1000)
    if trans_errs:
        out_metrics["transitivity_mae_ms"] = float(np.mean(trans_errs) * 1000)
    return out_metrics
