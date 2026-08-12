
from __future__ import annotations

from typing import Sequence

import numpy as np


def compute_phase_from_anchors(
    anchors: np.ndarray,
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    phi = np.full(n_samples, np.nan, dtype=np.float32)
    mask = np.zeros(n_samples, dtype=bool)
    if anchors.size < 2:
        return phi, mask
    a = np.asarray(anchors, dtype=np.int64)
    for k in range(len(a) - 1):
        start, end = int(a[k]), int(a[k + 1])
        if end <= start or end > n_samples:
            continue
        seg = np.arange(start, end, dtype=np.float32)
        phi[start:end] = (seg - start) / (end - start)
        mask[start:end] = True
    return phi, mask


def compute_phase_batch(
    anchor_lists: Sequence[np.ndarray],
    n_samples: int,
) -> tuple[np.ndarray, np.ndarray]:
    B = len(anchor_lists)
    phi = np.full((B, n_samples), np.nan, dtype=np.float32)
    mask = np.zeros((B, n_samples), dtype=bool)
    for b in range(B):
        phi_b, mask_b = compute_phase_from_anchors(anchor_lists[b], n_samples)
        phi[b] = phi_b
        mask[b] = mask_b
    return phi, mask


def phase_to_sincos(phi: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    rad = 2.0 * np.pi * phi
    return np.sin(rad), np.cos(rad)
