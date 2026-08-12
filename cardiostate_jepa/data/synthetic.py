
from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import Dataset

from .schemas import MODALITIES, MultimodalBatch

_CHANNELS = {"ecg": 12, "ppg": 1, "pcg": 1}
_DEFAULT_FS = {"ecg": 100.0, "ppg": 100.0, "pcg": 100.0}


class SyntheticMultimodalDataset(Dataset):

    ARG_KEYS = (
        "n_samples",
        "seconds",
        "fs",
        "latent_dim",
        "private_dim",
        "hr_low",
        "hr_high",
        "max_delay_ms",
        "noise_std",
        "missing_prob",
        "seed",
        "modalities",
    )

    def __init__(
        self,
        n_samples: int = 64,
        seconds: float = 4.0,
        fs: float = 100.0,
        latent_dim: int = 4,
        private_dim: int = 2,
        hr_low: float = 50.0,
        hr_high: float = 110.0,
        max_delay_ms: float = 120.0,
        noise_std: float = 0.05,
        missing_prob: float = 0.0,
        seed: int = 0,
        modalities: Tuple[str, ...] = MODALITIES,
    ) -> None:
        super().__init__()
        self.n = int(n_samples)
        self.seconds = float(seconds)
        self.fs = float(fs)
        self.T = int(round(self.seconds * self.fs))
        self.latent_dim = int(latent_dim)
        self.private_dim = int(private_dim)
        self.hr_low = float(hr_low)
        self.hr_high = float(hr_high)
        self.max_delay = float(max_delay_ms) / 1000.0
        self.noise_std = float(noise_std)
        self.missing_prob = float(missing_prob)
        self.seed = int(seed)
        self.modalities = tuple(m for m in modalities if m in MODALITIES)

        rng = np.random.default_rng(self.seed)
        self._W = {
            m: rng.normal(size=(_CHANNELS[m], self.latent_dim)).astype(np.float32)
            for m in self.modalities
        }
        self._Wp = {
            m: rng.normal(size=(_CHANNELS[m], self.private_dim)).astype(np.float32)
            for m in self.modalities
        }
        order = {"ecg": 0.0, "ppg": 0.6, "pcg": 0.3}
        self._delay = {m: self.max_delay * order.get(m, 0.0) for m in self.modalities}

    def __len__(self) -> int:
        return self.n

    def _latent(self, rng: np.random.Generator) -> Tuple[np.ndarray, np.ndarray]:
        t = np.arange(self.T) / self.fs
        hr = rng.uniform(self.hr_low, self.hr_high) / 60.0
        drift = 0.1 * np.sin(2 * np.pi * 0.1 * t + rng.uniform(0, 2 * np.pi))
        inst_freq = hr * (1.0 + drift)
        phase = 2 * np.pi * np.cumsum(inst_freq) / self.fs
        harmonics = []
        for k in range(1, self.latent_dim + 1):
            ph = rng.uniform(0, 2 * np.pi)
            harmonics.append(np.sin(k * phase + ph))
        latent = np.stack(harmonics, axis=0).astype(np.float32)
        return phase.astype(np.float32), latent

    def _observe(
        self, m: str, latent: np.ndarray, rng: np.random.Generator
    ) -> np.ndarray:
        T = self.T
        shift = int(round(self._delay[m] * self.fs))
        if shift > 0:
            shifted = np.concatenate([latent[:, :1].repeat(shift, axis=1), latent[:, :-shift]], axis=1)
        else:
            shifted = latent
        priv = rng.normal(size=(self.private_dim, T)).astype(np.float32)
        priv = np.cumsum(priv, axis=1) * 0.02
        lin = self._W[m] @ shifted + self._Wp[m] @ priv
        obs = np.tanh(lin).astype(np.float32)
        obs += rng.normal(scale=self.noise_std, size=obs.shape).astype(np.float32)
        return obs

    def __getitem__(self, idx: int) -> dict:
        rng = np.random.default_rng(self.seed * 1_000_003 + idx)
        phase, latent = self._latent(rng)
        signals: Dict[str, np.ndarray] = {}
        available: Dict[str, bool] = {}
        for m in self.modalities:
            drop = (
                self.missing_prob > 0
                and len(self.modalities) > 1
                and rng.random() < self.missing_prob
            )
            available[m] = not drop
            if drop:
                signals[m] = np.zeros((_CHANNELS[m], self.T), dtype=np.float32)
            else:
                signals[m] = self._observe(m, latent, rng)
        if not any(available.values()):
            m0 = self.modalities[0]
            available[m0] = True
            signals[m0] = self._observe(m0, latent, rng)
        return {
            "signals": signals,
            "available": available,
            "latent": latent,
            "phase": phase,
            "delays": dict(self._delay),
            "idx": int(idx),
        }

    def canonical_collate(self, dataset_id: str = "synthetic"):
        return _SyntheticCollator(self, dataset_id)


class _SyntheticCollator:

    def __init__(self, ds: SyntheticMultimodalDataset, dataset_id: str) -> None:
        self.ds = ds
        self.dataset_id = dataset_id

    def __call__(self, items: List[dict]) -> MultimodalBatch:
        b = len(items)
        T = self.ds.T
        signals: Dict[str, Optional[torch.Tensor]] = {m: None for m in MODALITIES}
        available: Dict[str, torch.Tensor] = {
            m: torch.zeros(b, dtype=torch.bool) for m in MODALITIES
        }
        sampling_rates = {m: 0.0 for m in MODALITIES}
        timestamps: Dict[str, Optional[torch.Tensor]] = {m: None for m in MODALITIES}
        tvec = (torch.arange(T, dtype=torch.float32) / self.ds.fs)

        for m in self.ds.modalities:
            sampling_rates[m] = self.ds.fs
            sig = torch.stack(
                [torch.from_numpy(items[i]["signals"][m]) for i in range(b)], dim=0
            )
            signals[m] = sig
            available[m] = torch.tensor(
                [bool(items[i]["available"][m]) for i in range(b)], dtype=torch.bool
            )
            timestamps[m] = tvec.unsqueeze(0).expand(b, -1).contiguous()

        latent = torch.stack([torch.from_numpy(items[i]["latent"]) for i in range(b)], dim=0)
        phase = torch.stack([torch.from_numpy(items[i]["phase"]) for i in range(b)], dim=0)
        delays = {
            (a, c): torch.tensor(
                [items[i]["delays"].get(c, 0.0) - items[i]["delays"].get(a, 0.0)
                 for i in range(b)],
                dtype=torch.float32,
            )
            for a in self.ds.modalities
            for c in self.ds.modalities
            if a != c
        }
        subject_id = [f"syn_{items[i]['idx']}" for i in range(b)]
        return MultimodalBatch(
            signals=signals,
            available=available,
            sampling_rates=sampling_rates,
            timestamps=timestamps,
            subject_id=subject_id,
            record_id=subject_id,
            dataset_id=[self.dataset_id] * b,
            sample_id=[f"{self.dataset_id}:{items[i]['idx']}" for i in range(b)],
            labels={"true_latent": latent, "true_phase": phase},
            metadata={"true_delays": delays, "synthetic": True},
        )
