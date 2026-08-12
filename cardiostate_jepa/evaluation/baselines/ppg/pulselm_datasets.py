"""
PyTorch Dataset adapters for the PulseLM HuggingFace benchmark.
Column names and label values verified by inspecting Manhph2211/PulseLM directly.

Each item returns {"ecg": (1, T) float32 tensor, "label": scalar tensor, "ecg_id": str}.
The key "ecg" matches the codebase convention (signal is PPG).

All subsets store the raw PPG in a column named "signal" at 125 Hz, 10 s → 1250 samples.
"""

from __future__ import annotations

import json
from typing import Dict, Optional

import numpy as np
import torch
from torch.utils.data import Dataset

_HF_REPO    = "Manhph2211/PulseLM"
_TARGET_LEN = 1250   # 10 s × 125 Hz (all PulseLM subsets)

# ── Per-task config (verified against actual HF dataset) ─────────────────────
# Fields:
#   subset      — HF subset name passed to load_dataset()
#   label_col   — column used as the prediction target
#   label_map   — {str: int} for string-valued labels (None = already numeric)
#   subject_col — column for subject ID used for patient-level aggregation
#                 (None = no subject grouping, use row index)
#   regression  — True for continuous targets, False for classification
#   level       — "patient" (mean-pool features per subject) |
#                 "segment" (treat each window independently)
#   n_classes   — number of classes (classification only, for reference)

PULSELM_TASKS: dict[str, dict] = {

    # ── Stress / affect ───────────────────────────────────────────────────────
    # wesad: stress_label ∈ {0=baseline, 1=stress, 2=amusement, 3=meditation}
    "wesad":          dict(subset="wesad",         label_col="stress_label",
                           label_map=None,          subject_col="subject_id",
                           regression=False, level="segment", n_classes=4),

    # ── Heart-rate regression ─────────────────────────────────────────────────
    "dalia_hr":       dict(subset="dalia",         label_col="heart_rate",
                           label_map=None,          subject_col="subject_id",
                           regression=True,  level="segment"),
    "earset_hr":      dict(subset="earset",        label_col="hr",
                           label_map=None,          subject_col="source",
                           regression=True,  level="segment"),

    # ── Activity classification ───────────────────────────────────────────────
    # dalia: activity_label ∈ {0..7}
    "dalia_activity": dict(subset="dalia",         label_col="activity_label",
                           label_map=None,          subject_col="subject_id",
                           regression=False, level="segment", n_classes=9),

    # ── Blood-pressure regression ─────────────────────────────────────────────
    # bcg / sensors / ppgbp / uci: SP = systolic, DP = diastolic
    "bcg_sbp":        dict(subset="bcg",           label_col="SP",
                           label_map=None,          subject_col="patient",
                           regression=True,  level="patient"),
    "bcg_dbp":        dict(subset="bcg",           label_col="DP",
                           label_map=None,          subject_col="patient",
                           regression=True,  level="patient"),
    "sensors_sbp":    dict(subset="sensors",       label_col="SP",
                           label_map=None,          subject_col="patient",
                           regression=True,  level="patient"),
    "sensors_dbp":    dict(subset="sensors",       label_col="DP",
                           label_map=None,          subject_col="patient",
                           regression=True,  level="patient"),
    "ppgbp_sbp":      dict(subset="ppgbp",         label_col="SP",
                           label_map=None,          subject_col="subject_id",
                           regression=True,  level="patient"),
    "ppgbp_dbp":      dict(subset="ppgbp",         label_col="DP",
                           label_map=None,          subject_col="subject_id",
                           regression=True,  level="patient"),
    "uci_sbp":        dict(subset="uci",           label_col="SP",
                           label_map=None,          subject_col=None,
                           regression=True,  level="segment"),
    "uci_dbp":        dict(subset="uci",           label_col="DP",
                           label_map=None,          subject_col=None,
                           regression=True,  level="segment"),

    # ── Arrhythmia classification ─────────────────────────────────────────────
    # ppgarrhythmia: label ∈ {0,1,2,3,4,5}  (6-class)
    "ppgarrhythmia":  dict(subset="ppgarrhythmia", label_col="label",
                           label_map=None,          subject_col="subject_id",
                           regression=False, level="patient", n_classes=6),

    # mimicperform: af_label ∈ {"non_af", "af"}  (binary, string labels)
    "mimicperform_af": dict(subset="mimicperform", label_col="af_label",
                            label_map={"non_af": 0, "af": 1},
                            subject_col="subject_id",
                            regression=False, level="patient", n_classes=2),

    # ── Sleep-disordered breathing ────────────────────────────────────────────
    # sdb: sdb_label ∈ {0,1,2,3}  (4-class: normal/mild/moderate/severe)
    "sdb":            dict(subset="sdb",           label_col="sdb_label",
                           label_map=None,          subject_col="subject_id",
                           regression=False, level="segment", n_classes=4),

    # ── BIDMC (ICU) ───────────────────────────────────────────────────────────
    # bidmc_spo2 excluded: test split contains only "normal" samples → AUROC undefined
    "bidmc_rr":   dict(subset="bidmc", label_col="qa", qa_key="rr_category",
                       label_map={"bradypnea": 0, "normal": 1, "tachypnea": 2},
                       subject_col="subject_id",
                       regression=False, level="segment", n_classes=3),

    # ── UQ VitalSigns (perioperative ICU) ────────────────────────────────────
    # rr_category in qa, but only present when rr numeric is not NaN → filter_nan_label
    # spo2_category excluded: test has 1 moderate_hypoxemia sample → AUROC undefined;
    #   use numeric spo2 column as regression instead
    "uqvitalsigns_rr":   dict(subset="uqvitalsigns", label_col="qa",
                               qa_key="rr_category", filter_nan_label=True,
                               label_map={"bradypnea": 0, "normal": 1, "tachypnea": 2},
                               subject_col="source",
                               regression=False, level="segment", n_classes=3),

    "uqvitalsigns_spo2": dict(subset="uqvitalsigns", label_col="spo2",
                               filter_nan_label=True,
                               subject_col="source",
                               regression=True, level="segment"),

    # ── WildPPG (in-the-wild wrist PPG) ──────────────────────────────────────
    # hr and hrv_rmssd are direct numeric columns; filter NaN just in case
    "wildppg_hr":    dict(subset="wildppg", label_col="hr",
                          filter_nan_label=True,
                          subject_col="source",
                          regression=True, level="segment"),

    "wildppg_rmssd": dict(subset="wildppg", label_col="hrv_rmssd",
                          filter_nan_label=True,
                          subject_col="source",
                          regression=True, level="segment"),
}


class PulseLMDataset(Dataset):
    """Wraps one HF split into the {"ecg", "label", "ecg_id"} interface."""

    def __init__(
        self,
        hf_split,
        label_col: str,
        subject_col: Optional[str],
        label_map: Optional[Dict[str, int]] = None,
        qa_key: Optional[str] = None,
        filter_nan_label: bool = False,
        target_len: int = _TARGET_LEN,
    ):
        data = list(hf_split)
        if filter_nan_label:
            def _is_valid(item):
                raw = item[label_col]
                if qa_key is not None:
                    qa = json.loads(raw) if isinstance(raw, str) else raw
                    return qa_key in qa
                return raw is not None and not (isinstance(raw, float) and np.isnan(raw))
            data = [item for item in data if _is_valid(item)]
        self.data        = data
        self.label_col   = label_col
        self.subject_col = subject_col
        self.label_map   = label_map or {}
        self.qa_key      = qa_key
        self.target_len  = target_len

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, idx: int) -> dict:
        item = self.data[idx]

        # Signal — all subsets store raw PPG in "signal" (125 Hz, 10 s)
        sig = np.asarray(item["signal"], dtype=np.float32)
        if sig.ndim == 1:
            sig = sig[np.newaxis]          # → (1, T)
        T = sig.shape[-1]
        if T < self.target_len:
            sig = np.pad(sig, ((0, 0), (0, self.target_len - T)))
        else:
            sig = sig[:, :self.target_len]

        # Label — label_map supports str→int (e.g. mimicperform af/non_af)
        #         and int→int (e.g. wesad_stress binary collapse)
        raw = item[self.label_col]
        if self.qa_key is not None:
            qa = json.loads(raw) if isinstance(raw, str) else raw
            raw = qa[self.qa_key]["answer"]
        if self.label_map:
            raw = self.label_map[raw]
        label = float(raw)

        # Subject ID
        if self.subject_col and self.subject_col in item:
            subj = str(item[self.subject_col])
        else:
            subj = str(idx)

        return {
            "ecg":    torch.from_numpy(np.ascontiguousarray(sig)),
            "label":  torch.tensor(label, dtype=torch.float32),
            "ecg_id": subj,
        }


def load_pulselm_splits(
    task_key: str,
    hf_repo: str = _HF_REPO,
    target_len: int = _TARGET_LEN,
) -> tuple[PulseLMDataset, PulseLMDataset, PulseLMDataset, dict]:
    """
    Load train / val / test splits for a named PulseLM task.
    Returns (train_ds, val_ds, test_ds, task_meta).
    """
    from datasets import load_dataset

    if task_key not in PULSELM_TASKS:
        raise ValueError(
            f"Unknown PulseLM task {task_key!r}. "
            f"Available: {sorted(PULSELM_TASKS)}")

    meta = PULSELM_TASKS[task_key]
    hf   = load_dataset(hf_repo, meta["subset"])

    def _wrap(split_name: str) -> PulseLMDataset:
        split = hf.get(split_name) or hf["train"]
        return PulseLMDataset(
            split,
            label_col=meta["label_col"],
            subject_col=meta["subject_col"],
            label_map=meta.get("label_map"),
            qa_key=meta.get("qa_key"),
            filter_nan_label=meta.get("filter_nan_label", False),
            target_len=target_len,
        )

    train_ds = _wrap("train")
    val_ds   = _wrap("validation") if "validation" in hf else _wrap("train")
    test_ds  = _wrap("test")       if "test"       in hf else _wrap("train")

    return train_ds, val_ds, test_ds, meta
