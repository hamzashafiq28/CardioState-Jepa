
from __future__ import annotations

from typing import Optional, Sequence

import numpy as np
from scipy.signal import find_peaks, hilbert



def detect_ecg_rpeaks(lead_ii: np.ndarray, fs: int) -> np.ndarray:
    sig = lead_ii.astype(np.float32, copy=False)
    if sig.size == 0 or not np.isfinite(sig).any():
        return np.zeros((0,), dtype=np.int64)
    prom = 0.3 * (np.nanmax(sig) - np.nanmin(sig) + 1e-8)
    peaks, _ = find_peaks(
        sig,
        distance=max(1, int(0.4 * fs)),
        prominence=prom,
    )
    return peaks.astype(np.int64)



def detect_pcg_s1(
    pcg: np.ndarray,
    fs: int,
    refractory_ms: float = 350.0,
    envelope_lowpass_hz: float = 30.0,
    s2_keep_every_other: bool = True,
) -> np.ndarray:
    if pcg.size == 0 or not np.isfinite(pcg).any():
        return np.zeros((0,), dtype=np.int64)
    analytic = hilbert(pcg.astype(np.float32, copy=False))
    env = np.abs(analytic).astype(np.float32)
    win = max(1, int(round(fs / max(envelope_lowpass_hz, 1.0))))
    kernel = np.ones(win, dtype=np.float32) / win
    env = np.convolve(env, kernel, mode="same")

    prom = 0.2 * (np.nanmax(env) - np.nanmin(env) + 1e-8)
    peaks, _ = find_peaks(
        env,
        distance=max(1, int(refractory_ms / 1000.0 * fs)),
        prominence=prom,
    )
    peaks = peaks.astype(np.int64)

    if s2_keep_every_other and peaks.size >= 3:
        median_dt = np.median(np.diff(peaks)) / fs
        implied_bpm = 60.0 / max(median_dt, 1e-6)
        if implied_bpm > 200.0:
            ev_even = env[peaks[::2]].sum()
            ev_odd = env[peaks[1::2]].sum() if peaks.size > 1 else 0.0
            peaks = peaks[0::2] if ev_even >= ev_odd else peaks[1::2]
    return peaks



def detect_ppg_upstroke(
    ppg: np.ndarray,
    fs: int,
    refractory_ms: float = 450.0,
    derivative_smooth_hz: float = 15.0,
) -> np.ndarray:
    if ppg.size == 0 or not np.isfinite(ppg).any():
        return np.zeros((0,), dtype=np.int64)
    x = ppg.astype(np.float32, copy=False)
    win = max(1, int(round(fs / max(derivative_smooth_hz, 1.0))))
    if win > 1:
        kernel = np.ones(win, dtype=np.float32) / win
        x = np.convolve(x, kernel, mode="same")
    deriv = np.diff(x, prepend=x[:1])
    prom = 0.3 * (np.nanmax(deriv) - np.nanmin(deriv) + 1e-8)
    peaks, _ = find_peaks(
        deriv,
        distance=max(1, int(refractory_ms / 1000.0 * fs)),
        prominence=prom,
    )
    return peaks.astype(np.int64)



def compute_ptt_per_beat(
    ecg_lead2: np.ndarray, ppg: np.ndarray,
    fs_ecg: int, fs_ppg: int,
    *,
    ptt_min_sec: float = 0.08,
    ptt_max_sec: float = 0.30,
) -> tuple[list[float], list[float], list[float]]:
    r_idx = detect_ecg_rpeaks(ecg_lead2, fs_ecg)
    up_idx = detect_ppg_upstroke(ppg, fs_ppg)
    r_sec = (r_idx.astype(np.float32) / float(fs_ecg)).tolist()
    up_sec = (up_idx.astype(np.float32) / float(fs_ppg)).tolist()
    up_arr = np.array(up_sec, dtype=np.float32)
    ptts: list[float] = []
    for r in r_sec:
        cands = up_arr[up_arr > r]
        if cands.size == 0:
            continue
        ptt = float(cands[0] - r)
        if ptt_min_sec <= ptt <= ptt_max_sec:
            ptts.append(ptt)
    return r_sec, up_sec, ptts



def detect_anchors(
    signal: np.ndarray,
    fs: int,
    modality: str,
    **kwargs,
) -> np.ndarray:
    if modality == "ecg":
        return detect_ecg_rpeaks(signal, fs=fs, **kwargs)
    if modality == "pcg":
        return detect_pcg_s1(signal, fs=fs, **kwargs)
    if modality == "ppg":
        return detect_ppg_upstroke(signal, fs=fs, **kwargs)
    raise ValueError(f"unknown modality {modality!r}; choose ecg|ppg|pcg")


def detect_anchors_batch(
    signals: np.ndarray | Sequence[np.ndarray],
    fs: int,
    modality: str,
    lead_idx: Optional[int] = None,
) -> list[np.ndarray]:
    if isinstance(signals, np.ndarray) and signals.ndim == 3:
        if lead_idx is None:
            lead_idx = 1 if (modality == "ecg" and signals.shape[1] > 1) else 0
        return [detect_anchors(signals[b, lead_idx], fs=fs, modality=modality)
                for b in range(signals.shape[0])]
    return [detect_anchors(s, fs=fs, modality=modality) for s in signals]
