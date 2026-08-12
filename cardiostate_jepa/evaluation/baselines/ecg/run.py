"""
ECG baseline linear-probe runner (MERL protocol).

Supports PTB-XL (super / sub / form / rhythm), CSN, CPSC, and any dataset
wired into build_downstream().

Protocol: MERL-style — frozen features → trainable nn.Linear head, Adam,
BCEWithLogitsLoss, MultiStepLR, best-val-epoch selection.
Three data-fraction settings: 1%, 10%, 100% (--shots 0.01 0.1 1.0).
Each setting is reported as macro-AUROC mean ± std over --seeds (default 0 1 2).

Example:
    python -m cardiostate_jepa.evaluation.baselines.ecg.run \\
        --model merl --dataset ptbxl --task super --device cuda

    python -m cardiostate_jepa.evaluation.baselines.ecg.run \\
        --model stmem --dataset ptbxl --task rhythm --shots 0.01 0.1 1.0 --seeds 0 1 2
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

import collections

from ....models.baselines.ecg.loaders import (
    ECG_BASELINES, extract_ecg_features, load_ecg_fm)
from ...downstream import build_downstream
from ....scripts.linear_probe import _macro_auroc, _mae, _max_f1, train_head
from ...fewshot import write_shots


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  subjects: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 0):
    rng = np.random.default_rng(seed)
    groups: dict = collections.defaultdict(list)
    for i, s in enumerate(subjects):
        groups[str(s)].append(i)
    keys = list(groups.keys())
    stats = []
    for _ in range(n_boot):
        chosen = rng.choice(len(keys), size=len(keys), replace=True)
        idx = np.concatenate([groups[keys[c]] for c in chosen])
        try:
            stats.append(metric_fn(y_true[idx], y_pred[idx]))
        except Exception:
            continue
    stats = np.asarray(stats, dtype=float)
    lo = float(np.nanpercentile(stats, 2.5)) if stats.size else float("nan")
    hi = float(np.nanpercentile(stats, 97.5)) if stats.size else float("nan")
    return lo, hi


# ── Few-shot subsampling (stratified for classification) ──────────────────────

def _subsample(Xtr: np.ndarray, ytr: np.ndarray, fraction: float, seed: int,
               regression: bool) -> tuple[np.ndarray, np.ndarray]:
    if fraction >= 1.0:
        return Xtr, ytr
    rng = np.random.RandomState(seed)
    if regression:
        n = len(ytr)
        k = max(2, int(round(fraction * n)))
        idx = rng.choice(n, size=min(k, n), replace=False)
        return Xtr[idx], ytr[idx]
    # stratified for multi-label: pick per-row based on first positive class
    # (PTB-XL is multi-hot; approximate stratification by dominant label)
    if ytr.ndim == 2:
        dom = ytr.argmax(axis=1)
    else:
        dom = ytr.astype(int)
    keep = []
    for c in np.unique(dom):
        ci = np.where(dom == c)[0]
        k = max(1, int(round(fraction * len(ci))))
        keep.extend(rng.choice(ci, size=min(k, len(ci)), replace=False).tolist())
    idx = np.array(sorted(keep))
    return Xtr[idx], ytr[idx]


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="ECG baseline linear probe (MERL protocol, few-shot)")
    ap.add_argument("--model", required=True, choices=list(ECG_BASELINES))
    ap.add_argument("--dataset", default="ptbxl",
                    help="downstream dataset: ptbxl | csn | cpsc")
    ap.add_argument("--task", required=True,
                    help="task within dataset: ptbxl→ super/sub/form/rhythm")
    ap.add_argument("--shots", type=float, nargs="+", default=[0.01],
                    help="fraction of training labels to use (default: 0.01 = 1%%); "
                         "pass 0.01 0.1 1.0 for the full 3-setting table")
    ap.add_argument("--seed", type=int, default=0,
                    help="random seed for linear head init")
    ap.add_argument("--epochs",       type=int,   default=100)
    ap.add_argument("--lr",           type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size",   type=int,   default=256,
                    help="linear-head training batch size")
    ap.add_argument("--batch-size-fm", type=int,  default=64,
                    help="feature-extraction batch size")
    ap.add_argument("--milestones", type=int, nargs="+", default=[40])
    ap.add_argument("--gamma",      type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--output", default=None,
                    help="base path for metrics.json; shot subdirs written alongside")
    args = ap.parse_args(argv)

    # ── Load dataset ──────────────────────────────────────────────────────────
    d = build_downstream(args.dataset, args.task)
    if d.modality != "ecg":
        ap.error(f"{args.dataset}/{args.task} has modality {d.modality!r}; ECG only.")

    # ── Load model ────────────────────────────────────────────────────────────
    model, feat_fn = load_ecg_fm(args.model, args.device)

    # ── Extract features once (frozen encoder) ────────────────────────────────
    print(f"[ecg] extracting features with {args.model} ...")
    with torch.no_grad():
        Xtr_np, ytr_np, _ = extract_ecg_features(
            model, feat_fn, d.train, args.device, bs=args.batch_size_fm)
        Xva_np, yva_np, _ = extract_ecg_features(
            model, feat_fn, d.val,   args.device, bs=args.batch_size_fm)
        Xte_np, yte_np, _ = extract_ecg_features(
            model, feat_fn, d.test,  args.device, bs=args.batch_size_fm)

    def _t(arr):
        t = torch.tensor(arr, dtype=torch.float32)
        return t[:, None] if t.ndim == 1 else t

    Xva = _t(Xva_np); yva = _t(yva_np)
    Xte = _t(Xte_np); yte = _t(yte_np)

    # subject IDs for bootstrap (sequential index, one per segment)
    te_subjects = np.arange(len(yte_np)).astype(str)

    # ── Run for each data-fraction setting ────────────────────────────────────
    shot_records = []
    for shot in sorted(set(args.shots)):
        torch.manual_seed(args.seed)
        np.random.seed(args.seed)
        Xs_np, ys_np = _subsample(Xtr_np, ytr_np, shot, args.seed, d.regression)
        Xtr_s = _t(Xs_np); ytr_s = _t(ys_np)
        pred = train_head(
            Xtr_s, ytr_s, Xva, yva, Xte, yte,
            regression=d.regression,
            device=args.device,
            epochs=args.epochs,
            lr=args.lr,
            wd=args.weight_decay,
            batch_size=args.batch_size,
            milestones=args.milestones,
            gamma=args.gamma,
        )

        if d.regression:
            metric = "mae"
            value  = float(_mae(yte_np, pred))
            ci_lo, ci_hi = _bootstrap_ci(
                yte_np.ravel(), pred.ravel(), te_subjects,
                lambda yt, yp: float(np.mean(np.abs(yt - yp))))
            metrics = {"mae": value}
        else:
            metric = "macro_auroc"
            value  = float(_macro_auroc(yte_np, pred))
            f1     = float(_max_f1(yte_np, pred))
            ci_lo, ci_hi = _bootstrap_ci(
                yte_np, pred, te_subjects,
                lambda yt, yp: _macro_auroc(yt, yp))
            metrics = {"macro_auroc": value, "max_f1": f1}

        n_used = int(len(Xs_np))
        print(f"  shot={shot:g}  n_train={n_used}  "
              f"{metric}={value:.4f}  CI95=[{ci_lo:.4f},{ci_hi:.4f}]")

        shot_records.append({
            "shot":    shot,
            "metric":  metric,
            "value":   value,
            "ci_low":  ci_lo,
            "ci_high": ci_hi,
            "n_train": n_used,
            "n_test":  int(len(yte_np)),
            "seed":    args.seed,
            "metrics": metrics,
        })

    # ── Write results ─────────────────────────────────────────────────────────
    base = {
        "model":      args.model,
        "baseline":   args.model,
        "dataset":    args.dataset,
        "task":       args.task,
        "modality":   "ecg",
        "protocol":   "merl_head",
        "regression": d.regression,
        "level":      "segment",
    }
    dst = args.output or (
        f"runs/ecg/{args.model}_{args.dataset}_{args.task}/metrics.json")
    write_shots(dst, base, shot_records)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
