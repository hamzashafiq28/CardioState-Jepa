"""Build an upload-ready Hugging Face repo folder for the CardioState-JEPA encoder.

Produces a self-contained folder with:
  config.json  model.safetensors  cardiostate_encoder.pt
  configuration_cardiostate.py  modeling_cardiostate.py  README.md (model card)

The heavy artifacts (~720 MB) are written to SCRATCH because work3 is near-quota.
Then it verifies the folder loads via AutoModel.from_pretrained(..., trust_remote_code=True).

    python hf_export/build_hf_repo.py
"""
from __future__ import annotations

import json
import os
import shutil
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
REPO = HERE.parent
sys.path.insert(0, str(HERE))     # import configuration_/modeling_ as top-level modules
sys.path.insert(0, str(REPO))     # import the cardiostate_jepa package

import torch  # noqa: E402
from cardiostate_jepa.config import load_config  # noqa: E402
from configuration_cardiostate import CardioStateConfig  # noqa: E402
from modeling_cardiostate import CardioStateModel  # noqa: E402

MODEL_YAML = REPO / "cardiostate_jepa/configs/model/cardiostate.yaml"
PT = REPO / "cardio_state_weights/cardiostate_encoder.pt"
OUT = Path(os.environ.get("HF_OUT", "./hf_repo"))


def main() -> int:
    assert PT.exists(), f"missing weights: {PT}"
    model_cfg = dict(load_config(str(MODEL_YAML)))
    print(f"[build] model cfg keys: {list(model_cfg)[:8]} ...")

    cfg = CardioStateConfig(model_cfg=model_cfg, feature="encoder", pooling="mean",
                            default_modality="ppg", default_fs=125.0)
    model = CardioStateModel(cfg).eval()

    sd = torch.load(PT, map_location="cpu", weights_only=False)
    missing, unexpected = model.load_state_dict(sd, strict=False)
    core_missing = [k for k in missing if k.startswith("core.")]
    print(f"[build] loaded weights: core_missing={len(core_missing)} unexpected={len(unexpected)}")
    assert not core_missing, f"missing core weights: {core_missing[:8]}"
    assert not unexpected, f"unexpected weights: {unexpected[:8]}"

    # register so save_pretrained writes auto_map + copies the code files
    CardioStateConfig.register_for_auto_class()
    CardioStateModel.register_for_auto_class("AutoModel")

    if OUT.exists():
        shutil.rmtree(OUT)
    OUT.mkdir(parents=True, exist_ok=True)
    model.save_pretrained(OUT, safe_serialization=True)

    # ensure code files + the raw .pt are present in the folder
    for f in ("configuration_cardiostate.py", "modeling_cardiostate.py"):
        shutil.copy(HERE / f, OUT / f)
    shutil.copy(PT, OUT / "cardiostate_encoder.pt")
    (OUT / "README.md").write_text(_MODEL_CARD, encoding="utf-8")

    print(f"[build] wrote -> {OUT}")
    for f in sorted(os.listdir(OUT)):
        sz = (OUT / f).stat().st_size
        print(f"        {f:32s} {sz/1e6:8.1f} MB")

    # show auto_map so we know trust_remote_code will resolve
    cj = json.loads((OUT / "config.json").read_text())
    print(f"[build] auto_map = {cj.get('auto_map')}")

    # ---- verify: reload from the folder exactly as an end-user would ----
    from transformers import AutoModel
    m = AutoModel.from_pretrained(str(OUT), trust_remote_code=True).eval()
    with torch.no_grad():
        ppg = torch.randn(2, 1, 1250)                 # 10 s @ 125 Hz
        out = m(ppg, modality="ppg", fs=125.0)
    print(f"[verify] pooler_output = {tuple(out.pooler_output.shape)} "
          f"(expected (2, 768)); last_hidden_state = {tuple(out.last_hidden_state.shape)}")
    assert out.pooler_output.shape == (2, 768)
    print("[verify] OK — AutoModel.from_pretrained(trust_remote_code=True) works.")
    print("[done-build]")
    return 0


_MODEL_CARD = """\
---
license: cc-by-nc-4.0
tags:
  - cardiac
  - ecg
  - ppg
  - pcg
  - foundation-model
  - jepa
library_name: transformers
pipeline_tag: feature-extraction
---

# CardioState-JEPA (shared cardiac encoder)

A single **shared encoder** for ECG, PPG, and PCG, trained with a delay-aware cross-modal
joint-embedding predictive architecture. This repo hosts the frozen encoder used for the
downstream results; it maps a waveform to a pooled **cardiac code**.

## Usage

```python
from transformers import AutoModel
import torch

model = AutoModel.from_pretrained("<user>/CardioState-Jepa", trust_remote_code=True).eval()

ppg = torch.randn(2, 1, 1250)                 # [batch, 1 ch, 10 s @ 125 Hz]
with torch.no_grad():
    out = model(ppg, modality="ppg", fs=125.0)
print(out.pooler_output.shape)                # (2, 768) cardiac code
```

`modality` is one of `"ecg"` (12 leads @ 500 Hz), `"ppg"` (1 ch @ 125 Hz), or
`"pcg"` (1 ch @ 4000 Hz); pass the matching `fs`.

> Requires `pip install` of the `cardiostate_jepa` package (the encoder architecture lives
> there). Files: `model.safetensors` (HF format), `cardiostate_encoder.pt` (raw state_dict),
> `config.json`, and the modeling code loaded via `trust_remote_code`.
"""


if __name__ == "__main__":
    raise SystemExit(main())
