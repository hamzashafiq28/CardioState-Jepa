
from dataclasses import dataclass

import numpy as np


@dataclass(frozen=True)
class ChannelStats:
    name: str
    mean: tuple
    std: tuple
    channels: tuple

    def as_numpy(self) -> tuple[np.ndarray, np.ndarray]:
        m = np.asarray(self.mean, dtype=np.float32).reshape(-1, 1)
        s = np.asarray(self.std, dtype=np.float32).reshape(-1, 1)
        return m, s


MIMIC_IV_ECG = ChannelStats(
    name="mimic-iv-ecg",
    channels=("I", "II", "III", "aVR", "aVF", "aVL",
              "V1", "V2", "V3", "V4", "V5", "V6"),
    mean=(0.023, 0.015, -0.007, -0.019, 0.004, 0.014,
          -0.018, -0.004, 0.002, 0.017, 0.022, 0.022),
    std=(0.155, 0.158, 0.166, 0.133, 0.143, 0.141,
         0.207, 0.282, 0.284, 0.253, 0.222, 0.197),
)

PTB_XL = ChannelStats(
    name="ptb-xl",
    channels=("I", "II", "III", "aVR", "aVF", "aVL",
              "V1", "V2", "V3", "V4", "V5", "V6"),
    mean=(-0.002, -0.002, 0.000, 0.002, -0.001, -0.001,
          0.000, -0.001, -0.002, -0.001, -0.001, -0.001),
    std=(0.191, 0.166, 0.173, 0.142, 0.149, 0.147,
         0.235, 0.338, 0.335, 0.299, 0.294, 0.242),
)


PRESETS = {
    "mimic-iv-ecg": MIMIC_IV_ECG,
    "ptb-xl": PTB_XL,
}


def get_stats(name: str) -> ChannelStats:
    if name not in PRESETS:
        raise KeyError(f"Unknown normalization preset {name!r}; "
                       f"available: {list(PRESETS)}")
    return PRESETS[name]
