
from __future__ import annotations

import logging
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .collate import CanonicalCollator
from .schemas import MODALITIES, MultimodalBatch

log = logging.getLogger("cardiostate_jepa.data.registry")


def _build_ptbxl(cfg: dict) -> Dataset:
    from .ptbxl_source import PTBXLDataset, build_pretrain_records

    folds = tuple(cfg.get("folds", (1, 2, 3, 4, 5, 6, 7, 8)))
    df = build_pretrain_records(cfg["ptbxl_root"], folds=folds)
    return PTBXLDataset(
        ptbxl_root=cfg["ptbxl_root"],
        df=df,
        target_length=int(cfg.get("target_length", 5000)),
        n_leads=int(cfg.get("n_leads", 12)),
        normalize=bool(cfg.get("normalize", True)),
        normalization=cfg.get("normalization", "per_sample_zscore"),
        normalization_preset=cfg.get("normalization_preset"),
        clamp=float(cfg.get("clamp", 10.0)),
        cache_in_memory=bool(cfg.get("cache_in_memory", False)),
    )


def _build_ecg_h5(cfg: dict) -> Dataset:
    from .ecg_sources import H5ECGDataset

    return H5ECGDataset(
        manifest_csv=cfg.get("manifest_csv"),
        h5_path=cfg.get("h5_path"),
        h5_root=cfg.get("h5_root"),
        ecg_key=cfg.get("ecg_key", "ecg"),
        target_length=int(cfg.get("target_length", 5000)),
        fs_original=cfg.get("fs_original"),
        n_leads=int(cfg.get("n_leads", 12)),
        normalize=bool(cfg.get("normalize", True)),
        normalization=cfg.get("normalization", "per_sample_zscore"),
        normalization_preset=cfg.get("normalization_preset"),
        clamp=float(cfg.get("clamp", 10.0)),
        cache_in_memory=bool(cfg.get("cache_in_memory", False)),
    )


def _build_signal_h5(cfg: dict) -> Dataset:
    from .signal_h5 import SignalH5Dataset

    return SignalH5Dataset(
        h5_path=cfg["h5_path"],
        signal_key=cfg.get("signal_key", "ppg"),
        subject_key=cfg.get("subject_key", "subject_idx"),
        fs_source=int(cfg.get("fs_source", 125)),
        fs_target=int(cfg.get("fs_target", 200)),
        target_seconds=float(cfg.get("target_seconds", 10.0)),
        max_records=cfg.get("max_records"),
        verbose=bool(cfg.get("verbose", False)),
    )


def _build_pcg_circor(cfg: dict) -> Dataset:
    from .pcg_circor import PCGDataset, build_pcg_records

    df, _classes = build_pcg_records(
        zip_path=cfg["zip_path"],
        task=cfg.get("task", "murmur"),
        drop_unknown=False,
    )
    fs_target = cfg.get("fs_target")
    target_seconds = float(cfg.get("target_seconds", 5.0))
    fs_for_len = int(fs_target) if fs_target else 4000
    return PCGDataset(
        df=df,
        zip_path=cfg["zip_path"],
        target_length=int(round(target_seconds * fs_for_len)),
        fs_target=int(fs_target) if fs_target else None,
        cache_in_memory=bool(cfg.get("cache_in_memory", False)),
    )


def _build_ppg_bp(cfg: dict) -> Dataset:
    from .ppg_bp import make_ppg_bp_splits

    train_ds, _val, _test, _classes = make_ppg_bp_splits(
        ppg_root=cfg["ppg_root"],
        task=cfg.get("task", "htn"),
        train_fraction=1.0,
        stratified_subsample=False,
    )
    return train_ds


def _build_ephnogram(cfg: dict) -> Dataset:
    from .paired_ephnogram import EphnogramPairedDataset

    return EphnogramPairedDataset(
        extracted_root=cfg["extracted_root"],
        split=cfg.get("split", "train"),
        ecg_seconds=float(cfg.get("ecg_seconds", 10.0)),
        pcg_seconds=float(cfg.get("pcg_seconds", 5.0)),
        ecg_fs_target=int(cfg.get("ecg_fs_target", 500)),
        pcg_fs_target=int(cfg.get("pcg_fs_target", 4000)),
        windows_per_record=int(cfg.get("windows_per_record", 30)),
        eval_windows_per_record=int(cfg.get("eval_windows_per_record", 1)),
    )


def _build_ppg_ext(cfg: dict) -> Dataset:
    from .paired_ppg_ext import PPGExtPairedDataset

    return PPGExtPairedDataset(
        root_dir=cfg["root_dir"],
        split=cfg.get("split", "train"),
        ecg_seconds=float(cfg.get("ecg_seconds", 10.0)),
        ppg_seconds=float(cfg.get("ppg_seconds", 10.0)),
        ecg_fs_target=int(cfg.get("ecg_fs_target", 500)),
        ppg_fs_target=int(cfg.get("ppg_fs_target", 200)),
        max_records=cfg.get("max_records"),
        windows_at_start=bool(cfg.get("windows_at_start", True)),
    )


def _build_vitaldb(cfg: dict) -> Dataset:
    from .vitaldb_source import VitalDBPairedDataset

    return VitalDBPairedDataset(
        root_dir=cfg["root_dir"],
        split=cfg.get("split", "train"),
        ecg_seconds=float(cfg.get("ecg_seconds", 10.0)),
        ppg_seconds=float(cfg.get("ppg_seconds", 10.0)),
        ecg_fs_target=float(cfg.get("ecg_fs_target", 500)),
        ppg_fs_target=float(cfg.get("ppg_fs_target", 200)),
        native_fs=float(cfg.get("native_fs", 500)),
        windows_per_record=int(cfg.get("windows_per_record", 20)),
        max_cases=cfg.get("max_cases"),
        windows_at_start=bool(cfg.get("windows_at_start", False)),
    )


def _build_vitaldb_shards(cfg: dict) -> Dataset:
    from .vitaldb_shards import VitalDBShardDataset

    return VitalDBShardDataset(
        root_dir=cfg["root_dir"],
        split=cfg.get("split", "train"),
        ecg_seconds=float(cfg.get("ecg_seconds", 10.0)),
        ppg_seconds=float(cfg.get("ppg_seconds", 10.0)),
        ecg_fs_target=float(cfg.get("ecg_fs_target", 500)),
        ppg_fs_target=float(cfg.get("ppg_fs_target", 200)),
        native_fs=float(cfg.get("native_fs", 500)),
        max_records=cfg.get("max_records"),
    )


def _build_senssmart(cfg: dict) -> Dataset:
    from .senssmart import SensSmartTriModalDataset

    return SensSmartTriModalDataset(
        root_dir=cfg.get("root_dir"),
        zip_path=cfg.get("zip_path"),
        split=cfg.get("split", "train"),
        ecg_seconds=float(cfg.get("ecg_seconds", 10.0)),
        ppg_seconds=float(cfg.get("ppg_seconds", 10.0)),
        pcg_seconds=float(cfg.get("pcg_seconds", 5.0)),
        ecg_fs_target=float(cfg.get("ecg_fs_target", 500)),
        ppg_fs_target=float(cfg.get("ppg_fs_target", 200)),
        pcg_fs_target=float(cfg.get("pcg_fs_target", 4000)),
        native_fs=float(cfg.get("native_fs", 1000)),
        windows_per_record=int(cfg.get("windows_per_record", 6)),
        ecg_lead=cfg.get("ecg_lead", "II"),
        ppg_channel=cfg.get("ppg_channel", "carotid_880nm"),
    )


def _build_synthetic(cfg: dict) -> Dataset:
    from .synthetic import SyntheticMultimodalDataset

    return SyntheticMultimodalDataset(**{k: v for k, v in cfg.items()
                                         if k in SyntheticMultimodalDataset.ARG_KEYS})


def _build_single_view(cfg: dict) -> Dataset:
    from .single_view import SingleModalityView

    inner = dict(cfg["inner"])
    if inner.get("type") not in SOURCE_BUILDERS:
        raise KeyError(f"single_view inner type {inner.get('type')!r} not registered")
    inner_ds = SOURCE_BUILDERS[inner["type"]](inner)
    return SingleModalityView(inner_ds, extract=cfg["extract"])


SOURCE_BUILDERS: Dict[str, Callable[[dict], Dataset]] = {
    "ptbxl_wfdb": _build_ptbxl,
    "ecg_h5": _build_ecg_h5,
    "mimic_h5": _build_ecg_h5,
    "ppg_h5": _build_signal_h5,
    "signal_h5": _build_signal_h5,
    "pcg_circor": _build_pcg_circor,
    "ppg_bp": _build_ppg_bp,
    "ephnogram_paired": _build_ephnogram,
    "ppg_ext_paired": _build_ppg_ext,
    "vitaldb_paired": _build_vitaldb,
    "vitaldb_shards": _build_vitaldb_shards,
    "senssmart_trimodal": _build_senssmart,
    "single_view": _build_single_view,
    "synthetic": _build_synthetic,
}


def _fs_map(cfg: dict) -> Dict[str, float]:
    fs: Dict[str, float] = {m: 0.0 for m in MODALITIES}
    mod = cfg["modality"]
    if mod == "ecg":
        fs["ecg"] = float(cfg.get("fs_original") or cfg.get("ecg_fs_target") or 500)
    elif mod == "ppg":
        fs["ppg"] = float(cfg.get("fs_target", 200))
    elif mod == "pcg":
        fs["pcg"] = float(cfg.get("fs_target", 4000))
    elif mod == "paired_ecg_ppg":
        fs["ecg"] = float(cfg.get("ecg_fs_target", 500))
        fs["ppg"] = float(cfg.get("ppg_fs_target", 200))
    elif mod == "paired_ecg_pcg":
        fs["ecg"] = float(cfg.get("ecg_fs_target", 500))
        fs["pcg"] = float(cfg.get("pcg_fs_target", 4000))
    elif mod == "tri_ecg_ppg_pcg":
        fs["ecg"] = float(cfg.get("ecg_fs_target", 500))
        fs["ppg"] = float(cfg.get("ppg_fs_target", 200))
        fs["pcg"] = float(cfg.get("pcg_fs_target", 4000))
    return fs


def build_source(key: str, cfg: dict, augment: Optional[dict] = None) -> Tuple[Dataset, str, CanonicalCollator]:
    src_type = cfg["type"]
    if src_type not in SOURCE_BUILDERS:
        raise KeyError(
            f"unknown source type {src_type!r} for source {key!r}; "
            f"registered: {sorted(SOURCE_BUILDERS)}"
        )
    modality = cfg["modality"]
    dataset = SOURCE_BUILDERS[src_type](cfg)
    if cfg.get("filter_quality"):
        from .quality_filter import QualityFilteredDataset
        dataset = QualityFilteredDataset(
            dataset, max_retries=int(cfg.get("filter_max_retries", 8)),
            min_std=float(cfg.get("filter_min_std", 1e-4)))
    if cfg.get("detect_beats"):
        from .beat_anchor import BeatAnchoredDataset
        dataset = BeatAnchoredDataset(
            dataset, modality=modality, fs=_fs_map(cfg).get(modality, 0.0),
            lead_idx=cfg.get("beat_lead_idx"), cache_path=cfg.get("beat_cache"))
    aug = cfg.get("augment", augment)
    if hasattr(dataset, "canonical_collate"):
        collator = dataset.canonical_collate(dataset_id=key)
    else:
        collator = CanonicalCollator(modality, _fs_map(cfg), dataset_id=key, augment=aug)
    return dataset, modality, collator


class MixedLoader:

    def __init__(
        self,
        loaders: Dict[str, DataLoader],
        weights: Dict[str, float],
        modalities: Dict[str, str],
        steps_per_epoch: int,
        seed: int = 0,
    ) -> None:
        self.keys = list(loaders.keys())
        self.loaders = loaders
        self.modalities = modalities
        w = np.array([max(0.0, float(weights[k])) for k in self.keys], dtype=np.float64)
        if w.sum() <= 0:
            raise ValueError("all source weights are zero")
        self.probs = w / w.sum()
        self.steps_per_epoch = int(steps_per_epoch)
        self.rng = np.random.default_rng(seed)
        self._iters = {k: iter(v) for k, v in loaders.items()}

    def _next_from(self, key: str) -> MultimodalBatch:
        try:
            return next(self._iters[key])
        except StopIteration:
            self._iters[key] = iter(self.loaders[key])
            return next(self._iters[key])

    def __len__(self) -> int:
        return self.steps_per_epoch

    def __iter__(self):
        for _ in range(self.steps_per_epoch):
            key = self.keys[int(self.rng.choice(len(self.keys), p=self.probs))]
            yield self._next_from(key)


def build_pretrain_loaders(
    data_cfg: dict,
    *,
    seed: int = 0,
    skip_missing: bool = False,
    enabled_modalities: Optional[List[str]] = None,
) -> MixedLoader:
    batch_size = int(data_cfg.get("batch_size", 32))
    num_workers = int(data_cfg.get("num_workers", 0))
    steps = int(data_cfg.get("steps_per_epoch", 100))
    sources = data_cfg["modalities"]
    global_augment = data_cfg.get("augment")

    loaders: Dict[str, DataLoader] = {}
    weights: Dict[str, float] = {}
    modalities: Dict[str, str] = {}
    skipped: List[Tuple[str, str]] = []

    for key, cfg in sources.items():
        mod = cfg["modality"]
        if enabled_modalities is not None and mod not in enabled_modalities:
            continue
        try:
            dataset, modality, collator = build_source(key, cfg, augment=global_augment)
        except Exception as exc:
            if skip_missing:
                log.warning("skipping source %s (%s): %s", key, cfg.get("type"), exc)
                skipped.append((key, str(exc)))
                continue
            raise
        dl_kwargs = dict(
            batch_size=batch_size,
            shuffle=True,
            num_workers=num_workers,
            collate_fn=collator,
            drop_last=True,
            persistent_workers=bool(num_workers > 0),
            pin_memory=True,
        )
        if num_workers > 0:
            dl_kwargs["prefetch_factor"] = int(data_cfg.get("prefetch_factor", 4))
        loaders[key] = DataLoader(dataset, **dl_kwargs)
        weights[key] = float(cfg.get("weight", 1.0))
        modalities[key] = modality

    if not loaders:
        raise RuntimeError(
            "no usable data sources "
            f"(enabled_modalities={enabled_modalities}; skipped={skipped})"
        )
    loader = MixedLoader(loaders, weights, modalities, steps, seed=seed)
    loader.skipped = skipped
    return loader
