
from __future__ import annotations

from typing import Dict, Optional, Tuple

import numpy as np
import torch
import torch.nn.functional as F

_FWD: Dict[Tuple[str, str], Tuple[str, str, float, float]] = {
    ("ecg", "pcg"): ("r_peaks_sec", "s1_times_sec", 0.0, 0.20),
    ("ecg", "ppg"): ("r_peaks_sec", "ppg_upstrokes_sec", 0.05, 0.45),
    ("pcg", "ppg"): ("s1_times_sec", "ppg_upstrokes_sec", 0.0, 0.40),
}

_MIN_BEATS = 3


def _event_delay(src, tgt, lo: float, hi: float, min_beats: int = _MIN_BEATS) -> float:
    s = np.asarray(src, dtype=np.float64).ravel()
    t = np.asarray(tgt, dtype=np.float64).ravel()
    if s.size == 0 or t.size == 0:
        return float("nan")
    deltas = []
    for x in s:
        d = t - x
        d = d[(d >= lo) & (d <= hi)]
        if d.size:
            deltas.append(float(d.min()))
    d = np.asarray(deltas)
    if d.size < min_beats:
        return float("nan")
    med = np.median(d)
    mad = np.median(np.abs(d - med)) + 1e-9
    keep = d[np.abs(d - med) <= 3.0 * mad]
    return float(np.median(keep)) if keep.size >= min_beats else float("nan")


def supervised_delay_loss(delay_estimates: Dict[Tuple[str, str], torch.Tensor],
                          anchors: Dict[str, list], batch_size: int, *,
                          huber_delta: float = 0.05, device=None) -> Optional[Dict[str, torch.Tensor]]:
    if device is None:
        device = next((d.device for d in delay_estimates.values()), torch.device("cpu"))

    fwd_refs: Dict[Tuple[str, str], torch.Tensor] = {}
    for (m, n), (sa, ta, lo, hi) in _FWD.items():
        sl, tl = anchors.get(sa), anchors.get(ta)
        if not sl or not tl:
            continue
        vals = [_event_delay(sl[b], tl[b], lo, hi) for b in range(batch_size)]
        fwd_refs[(m, n)] = torch.tensor(vals, dtype=torch.float32, device=device)
    if not fwd_refs:
        return None

    terms, n_valid = [], 0
    for (m, n), delay in delay_estimates.items():
        if (m, n) in fwd_refs:
            ref = fwd_refs[(m, n)]
        elif (n, m) in fwd_refs:
            ref = -fwd_refs[(n, m)]
        else:
            continue
        finite = torch.isfinite(ref)
        if not bool(finite.any()):
            continue
        d = delay.float()
        ref_b = ref[:, None].expand_as(d)
        sel = finite[:, None].expand_as(d)
        terms.append(F.huber_loss(d[sel], ref_b[sel], delta=huber_delta, reduction="mean"))
        n_valid += int(sel.sum())
    if not terms:
        return None
    return {"delay_sup": torch.stack(terms).mean(),
            "n": torch.tensor(float(n_valid), device=device)}
