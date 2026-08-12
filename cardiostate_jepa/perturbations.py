
import random

import numpy as np
import torch



def adjust_channel_dependency(ecg: torch.Tensor) -> torch.Tensor:
    ecg[2] = ecg[1] - ecg[0]
    ecg[3] = -(ecg[1] + ecg[0]) / 2
    ecg[4] = ecg[0] - ecg[1] / 2
    ecg[5] = ecg[1] - ecg[0] / 2
    return ecg



class PowerlineNoise:

    def __init__(
        self,
        max_amplitude: float = 0.5,
        min_amplitude: float = 0.0,
        p: float = 1.0,
        freq: int = 500,
        dependency: bool = True,
    ):
        self.max_amplitude = max_amplitude
        self.min_amplitude = min_amplitude
        self.freq = freq
        self.p = p
        self.dependency = dependency

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        new_sample = sample.clone()
        if self.p > np.random.uniform(0, 1):
            csz, tsz = new_sample.shape
            amp = np.random.uniform(self.min_amplitude, self.max_amplitude, size=(1, 1))
            f = 50 if np.random.uniform(0, 1) > 0.5 else 60
            t = np.linspace(0, tsz - 1, tsz)
            phase = np.random.uniform(0, 2 * np.pi)
            noise = np.cos(2 * np.pi * f * (t / self.freq) + phase)
            new_sample = new_sample + torch.tensor(noise * amp, dtype=new_sample.dtype)
            if self.dependency:
                new_sample = adjust_channel_dependency(new_sample)
        return new_sample.float()


class EMGNoise:

    def __init__(
        self,
        max_amplitude: float = 0.5,
        min_amplitude: float = 0.0,
        p: float = 1.0,
        dependency: bool = True,
    ):
        self.max_amplitude = max_amplitude
        self.min_amplitude = min_amplitude
        self.p = p
        self.dependency = dependency

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        new_sample = sample.clone()
        if self.p > np.random.uniform(0, 1):
            csz, tsz = new_sample.shape
            amp = np.random.uniform(self.min_amplitude, self.max_amplitude, size=(csz, 1))
            noise = np.random.normal(0, 1, (csz, tsz)).astype(np.float32)
            new_sample = new_sample + torch.tensor(noise * amp)
            if self.dependency:
                new_sample = adjust_channel_dependency(new_sample)
        return new_sample.float()


class BaselineShift:

    def __init__(
        self,
        max_amplitude: float = 0.25,
        min_amplitude: float = 0.0,
        shift_ratio: float = 0.2,
        num_segment: int = 1,
        freq: int = 500,
        dependency: bool = False,
        p: float = 1.0,
    ):
        self.max_amplitude = max_amplitude
        self.min_amplitude = min_amplitude
        self.shift_ratio = shift_ratio
        self.num_segment = num_segment
        self.freq = freq
        self.p = p
        self.dependency = dependency

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        new_sample = sample.clone()
        if self.p > np.random.uniform(0, 1):
            csz, tsz = new_sample.shape
            shift_length = tsz * self.shift_ratio
            amp_channel = np.random.choice([1, -1], size=(csz, 1))
            amp_general = np.random.uniform(
                self.min_amplitude, self.max_amplitude, size=(1, 1)
            )
            amp = amp_channel * amp_general
            noise = np.zeros((csz, tsz), dtype=np.float32)
            for _ in range(self.num_segment):
                seg_len = int(np.random.normal(shift_length, shift_length * 0.2))
                seg_len = max(1, seg_len)
                t0 = int(np.random.uniform(0, max(1, tsz - seg_len)))
                t1 = min(t0 + seg_len, tsz)
                noise[:, t0:t1] = 1.0
            new_sample = new_sample + torch.tensor(noise * amp)
            if self.dependency:
                new_sample = adjust_channel_dependency(new_sample)
        return new_sample.float()


class BaselineWander:

    def __init__(
        self,
        max_amplitude: float = 0.5,
        min_amplitude: float = 0.0,
        p: float = 1.0,
        max_freq: float = 0.5,
        min_freq: float = 0.01,
        k: int = 3,
        freq: int = 500,
        dependency: bool = True,
    ):
        self.max_amplitude = max_amplitude
        self.min_amplitude = min_amplitude
        self.max_freq = max_freq
        self.min_freq = min_freq
        self.k = k
        self.freq = freq
        self.p = p
        self.dependency = dependency

    def _single_wander(self, tsz: int) -> np.ndarray:
        f = np.random.uniform(self.min_freq, self.max_freq)
        t = np.linspace(0, tsz - 1, tsz)
        phase = np.random.uniform(0, 2 * np.pi)
        return np.cos(2 * np.pi * f * (t / self.freq) + phase)

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        new_sample = sample.clone()
        if self.p > np.random.uniform(0, 1):
            csz, tsz = new_sample.shape
            amp_channel = np.random.normal(1, 0.5, size=(csz, 1)).astype(np.float32)
            amp_general = np.random.uniform(
                self.min_amplitude, self.max_amplitude, size=self.k
            )
            noise = np.zeros((1, tsz), dtype=np.float32)
            for k in range(self.k):
                noise += self._single_wander(tsz) * amp_general[k]
            noise = (noise * amp_channel).astype(np.float32)
            new_sample = new_sample + torch.tensor(noise)
            if self.dependency:
                new_sample = adjust_channel_dependency(new_sample)
        return new_sample.float()


class RandomLeadsMask:

    def __init__(
        self,
        p: float = 1.0,
        mask_leads_selection: str = "random",
        mask_leads_prob: float = 0.5,
        mask_leads_condition=None,
    ):
        self.p = p
        self.mask_leads_prob = mask_leads_prob
        self.mask_leads_selection = mask_leads_selection
        self.mask_leads_condition = mask_leads_condition

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        if self.p >= np.random.uniform(0, 1):
            new_sample = torch.zeros_like(sample)
            if self.mask_leads_selection == "random":
                survivors = (
                    np.random.uniform(0, 1, size=sample.shape[0])
                    >= self.mask_leads_prob
                )
                new_sample[survivors] = sample[survivors]
            elif self.mask_leads_selection == "conditional":
                (n1, n2) = self.mask_leads_condition
                assert 0 <= n1 <= 6 and 0 <= n2 <= 6
                s1 = np.array(random.sample(list(np.arange(6)), 6 - n1))
                s2 = np.array(random.sample(list(np.arange(6)), 6 - n2)) + 6
                new_sample[s1] = sample[s1]
                new_sample[s2] = sample[s2]
            return new_sample.float()
        return sample.clone().float()



class AugmentationPipeline:

    def __init__(self, augmentations: list):
        self.augmentations = augmentations

    def __call__(self, sample: torch.Tensor) -> torch.Tensor:
        for aug in self.augmentations:
            sample = aug(sample)
        return sample


def build_pretrain_augmentations(
    powerline_prob: float = 0.3,
    emg_prob: float = 0.3,
    baseline_shift_prob: float = 0.2,
    baseline_wander_prob: float = 0.3,
    lead_mask_prob_aug: float = 0.2,
    max_amplitude: float = 0.3,
) -> AugmentationPipeline:
    return AugmentationPipeline([
        BaselineWander(max_amplitude=max_amplitude, p=baseline_wander_prob),
        BaselineShift(max_amplitude=max_amplitude / 2, p=baseline_shift_prob),
        PowerlineNoise(max_amplitude=max_amplitude, p=powerline_prob),
        EMGNoise(max_amplitude=max_amplitude, p=emg_prob),
        RandomLeadsMask(p=lead_mask_prob_aug, mask_leads_prob=0.3),
    ])


def build_finetune_augmentations(
    powerline_prob: float = 0.1,
    baseline_wander_prob: float = 0.15,
    max_amplitude: float = 0.15,
) -> AugmentationPipeline:
    return AugmentationPipeline([
        BaselineWander(max_amplitude=max_amplitude, p=baseline_wander_prob),
        PowerlineNoise(max_amplitude=max_amplitude, p=powerline_prob),
    ])
