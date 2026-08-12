
import hashlib
import re
from pathlib import Path
from typing import Optional

import pandas as pd

_PID_RE = re.compile(r"p(\d+)_s\d+")


def _parse_patient_id(h5_key: str) -> str:
    m = _PID_RE.match(str(h5_key))
    if m is None:
        return str(h5_key)
    return m.group(1)


def _hash_bucket(patient_id: str, buckets: int) -> int:
    h = hashlib.sha1(patient_id.encode("utf-8")).hexdigest()
    return int(h, 16) % buckets


def split_manifest_by_patient(
    manifest_csv: str,
    out_dir: Optional[str] = None,
    val_fraction: float = 0.10,
    buckets: int = 100,
) -> tuple[pd.DataFrame, pd.DataFrame]:
    df = pd.read_csv(manifest_csv)
    if "h5_key" not in df.columns:
        raise ValueError(f"manifest at {manifest_csv} has no 'h5_key' column")

    val_buckets = max(1, int(round(val_fraction * buckets)))
    df["_patient_id"] = df["h5_key"].map(_parse_patient_id)
    df["_bucket"] = df["_patient_id"].map(lambda pid: _hash_bucket(pid, buckets))

    val_mask = df["_bucket"] < val_buckets
    train_df = df[~val_mask].drop(columns=["_patient_id", "_bucket"]).reset_index(drop=True)
    val_df = df[val_mask].drop(columns=["_patient_id", "_bucket"]).reset_index(drop=True)

    if out_dir is not None:
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        train_df.to_csv(out_dir / "train.csv", index=False)
        val_df.to_csv(out_dir / "val.csv", index=False)

    train_pids = set(train_df["h5_key"].map(_parse_patient_id))
    val_pids = set(val_df["h5_key"].map(_parse_patient_id))
    overlap = train_pids & val_pids
    assert not overlap, f"patient leakage: {len(overlap)} patients in both splits"

    return train_df, val_df
