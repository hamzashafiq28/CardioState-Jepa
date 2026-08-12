
from __future__ import annotations

from dataclasses import dataclass
from typing import List, Optional

P = "./data"


@dataclass
class Downstream:
    dataset: str
    task: str
    modality: str
    fs: float
    regression: bool
    train: object
    val: object
    test: object
    classes: List[str]
    level: str = "patient"


AVAILABLE_TASKS = [
    ("ptbxl", "super", False),
    ("ptbxl", "sub", False),
    ("ptbxl", "form", False),
    ("ptbxl", "rhythm", False),
    ("circor", "murmur", False),
    ("circor", "outcome", False),
    ("cinc2016", "abnormal", False),
    ("pcg_hr", "hr", True),
    ("ppg_bp", "htn", False),
    ("ppg_bp", "sbp", True),
    ("ppg_bp", "dbp", True),
    ("ppg_bp", "hr", True),
    ("dalia", "hr", True),
    ("dalia", "activity", False),
    ("wesad", "stress", False),
    ("wesad", "affect", False),
    ("vitaldb", "hr", True),
]


def build_downstream(dataset: str, task: str, *, train_fraction: float = 1.0) -> Downstream:
    if dataset == "ptbxl":
        from ..data.ecg_downstream import make_ptbxl_datasets
        tr, va, te, cls = make_ptbxl_datasets(task)
        return Downstream(dataset, task, "ecg", 500.0, False, tr, va, te, cls, level="segment")
    if dataset == "csn":
        from ..data.ecg_downstream import make_csn_datasets
        tr, va, te, cls = make_csn_datasets(task)
        return Downstream(dataset, task, "ecg", 500.0, False, tr, va, te, cls, level="segment")
    if dataset == "cpsc":
        from ..data.ecg_downstream import make_cpsc_datasets
        tr, va, te, cls = make_cpsc_datasets(task)
        return Downstream(dataset, task, "ecg", 500.0, False, tr, va, te, cls, level="segment")
    if dataset == "circor":
        from ..data.pcg_circor import make_pcg_splits
        tr, va, te, cls = make_pcg_splits(
            zip_path=f"{P}/PCG/the-circor-digiscope-phonocardiogram-dataset-1.0.3.zip",
            task=task, train_fraction=train_fraction, stratified_subsample=False)
        return Downstream(dataset, task, "pcg", 4000.0, False, tr, va, te, cls)
    if dataset == "cinc2016":
        import os
        from ..data.pcg_cinc2016 import make_cinc2016_splits
        full = os.environ.get("CINC2016_FULL", "1") != "0"    # default full-length (any-length stem); 0 = 5 s crop
        split_mode = os.environ.get("CINC_SPLIT", "record")   # record | database (device-disjoint)
        test_dbs = tuple(os.environ.get("CINC_TEST_DBS", "d,f").split(","))
        val_dbs = tuple(os.environ.get("CINC_VAL_DBS", "c").split(","))
        tr, va, te, cls = make_cinc2016_splits(
            zip_path=f"{P}/PCG/classification-of-heart-sound-recordings-the-physionet"
                     f"computing-in-cardiology-challenge-2016-1.0.0.zip",
            task=task, train_fraction=train_fraction, stratified_subsample=False, full_length=full,
            split_mode=split_mode, test_dbs=test_dbs, val_dbs=val_dbs)
        return Downstream(dataset, task, "pcg", 4000.0, False, tr, va, te, cls)
    if dataset == "ppg_bp":
        from ..data.ppg_bp import make_ppg_bp_splits
        reg = task in ("sbp", "dbp", "hr")
        tr, va, te, cls = make_ppg_bp_splits(
            ppg_root=f"{P}/PPG_BP_temp", task=task,
            train_fraction=train_fraction, stratified_subsample=False)
        return Downstream(dataset, task, "ppg", 125.0, reg, tr, va, te, cls)
    if dataset == "dalia":
        from ..data.ppg_affect import build_dalia
        tr, va, te, cls = build_dalia(task)
        return Downstream(dataset, task, "ppg", 125.0, task == "hr", tr, va, te, cls, level="segment")
    if dataset == "wesad":
        from ..data.ppg_affect import build_wesad
        tr, va, te, cls = build_wesad(task)
        return Downstream(dataset, task, "ppg", 125.0, False, tr, va, te, cls, level="segment")
    if dataset == "vitaldb":
        from ..data.vitaldb_downstream import build_vitaldb
        tr, va, te, cls = build_vitaldb(task)
        return Downstream(dataset, task, "ppg", 125.0, True, tr, va, te, cls, level="segment")
    if dataset == "pcg_hr":
        from ..data.pcg_hr_downstream import build_pcg_hr
        tr, va, te, cls = build_pcg_hr(task)
        return Downstream(dataset, task, "pcg", 4000.0, True, tr, va, te, cls, level="segment")
    raise ValueError(f"unknown downstream dataset {dataset!r}")
