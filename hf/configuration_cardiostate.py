"""Hugging Face config for the CardioState-JEPA shared encoder.

Self-contained: holds the CardioState-JEPA architecture dict (the contents of
`configs/model/cardiostate.yaml`) plus which pooled feature to expose, so
`AutoModel.from_pretrained(..., trust_remote_code=True)` can rebuild the encoder.
"""
from __future__ import annotations

from transformers import PretrainedConfig


class CardioStateConfig(PretrainedConfig):
    model_type = "cardiostate_jepa"

    def __init__(
        self,
        model_cfg: dict | None = None,
        feature: str = "encoder",          # "encoder" (768-d) | "shared" (256-d cardiac code)
        pooling: str = "mean",             # "mean" | "cls"
        default_modality: str = "ppg",     # ecg | ppg | pcg
        default_fs: float = 125.0,         # ecg=500, ppg=125, pcg=4000
        **kwargs,
    ):
        super().__init__(**kwargs)
        self.model_cfg = dict(model_cfg or {})
        self.feature = feature
        self.pooling = pooling
        self.default_modality = default_modality
        self.default_fs = float(default_fs)
