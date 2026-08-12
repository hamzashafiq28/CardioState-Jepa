"""Hugging Face wrapper for the CardioState-JEPA shared encoder.

`AutoModel.from_pretrained("<repo>", trust_remote_code=True)` returns a model whose
`forward(signal, modality, fs)` produces the pooled cardiac code in `.pooler_output`.

Requires the `cardiostate_jepa` package to be importable (pip install the repo), since
the encoder architecture is defined there. Only the shared encoder (`core`) is kept —
the predictor / EMA-target / aligner used during pretraining are dropped.
"""
from __future__ import annotations

import torch
from transformers import PreTrainedModel
from transformers.modeling_outputs import BaseModelOutputWithPooling

try:                                   # relative import when loaded as a package (HF Hub)
    from .configuration_cardiostate import CardioStateConfig
except ImportError:                    # absolute import when loaded as a top-level module
    from configuration_cardiostate import CardioStateConfig


class CardioStateModel(PreTrainedModel):
    config_class = CardioStateConfig
    base_model_prefix = "core"
    main_input_name = "signal"

    def __init__(self, config: CardioStateConfig):
        super().__init__(config)
        from cardiostate_jepa.models import CardioStateJEPA

        # Build the full JEPA to obtain a correctly-wired encoder stack, then keep
        # only `core` (stems + shared Transformer encoder + projector).
        self.core = CardioStateJEPA(dict(config.model_cfg)).core
        self.feature = config.feature
        self.pooling = config.pooling
        self.post_init()               # HF bookkeeping (tied-weights maps, etc.)

    # weights always come from a checkpoint; no random re-init needed
    def _init_weights(self, module):
        pass

    def forward(
        self,
        signal: torch.Tensor,          # [B, C, T]  (ECG: 12 leads @500Hz, PPG/PCG: 1 ch)
        modality: str | None = None,   # "ecg" | "ppg" | "pcg"
        fs: float | None = None,       # sampling rate of `signal`
        return_dict: bool = True,
        **kwargs,
    ) -> BaseModelOutputWithPooling:
        modality = modality or self.config.default_modality
        fs = float(fs if fs is not None else self.config.default_fs)

        tokens, _ = self.core.tokenize(signal, modality, fs)
        hidden = self.core.encode(tokens)                       # [B, N, 768]
        feats = (self.core.projector.project_shared(hidden)
                 if self.feature == "shared" else hidden)       # 256-d shared or 768-d encoder
        pooled = feats.mean(dim=1) if self.pooling == "mean" else feats[:, 0]

        if not return_dict:
            return (feats, pooled)
        return BaseModelOutputWithPooling(last_hidden_state=feats, pooler_output=pooled)
