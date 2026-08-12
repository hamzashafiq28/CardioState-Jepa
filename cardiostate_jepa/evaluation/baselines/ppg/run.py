"""
PPG baseline linear-probe runner (MERL-style linear head, unified with ECG).

Protocol: frozen encoder → trainable nn.Linear head, Adam, BCEWithLogitsLoss
(classification) or MSELoss (regression), MultiStepLR, best-val-epoch selection.
100% training data by default; train/val/test splits are used as-is.
Metric reported as mean ± std over --seeds, plus 95% bootstrap CI.

Example:
    python -m cardiostate_jepa.evaluation.baselines.ppg.run \\
        --model papagei_s --dataset pulselm --task wesad --device cuda

    python -m cardiostate_jepa.evaluation.baselines.ppg.run \\
        --model pulseppg --dataset pulselm --task bcg_sbp --device cuda
"""

from __future__ import annotations

import argparse

import numpy as np
import torch

from ....models.baselines.ppg.loaders import (
    PPG_BASELINES, extract_ppg_features, load_ppg_fm)
from ....scripts.linear_probe import _macro_auroc, _mae, _max_f1, train_head
from ...fewshot import write_shots

_BUILTIN_PPG = {"ppg_bp", "dalia", "wesad", "vitaldb"}


def _load_builtin(dataset: str, task: str):
    from ....evaluation.downstream import build_downstream
    return build_downstream(dataset, task)


def _load_pulselm(task_key: str):
    from .pulselm_datasets import load_pulselm_splits, PULSELM_TASKS
    train_ds, val_ds, test_ds, meta = load_pulselm_splits(task_key)
    n_classes = PULSELM_TASKS[task_key].get("n_classes", None)

    class _D:
        train      = train_ds
        val        = val_ds
        test       = test_ds
        regression = meta["regression"]
        level      = meta["level"]
        dataset    = "pulselm"
        task       = task_key
        modality   = "ppg"
        n_cls      = n_classes   # None for regression

    return _D()


def _to_tensor(y: np.ndarray, regression: bool, n_cls: int | None):
    """Convert flat label array to (N, C) tensor suitable for train_head."""
    y = y.ravel()
    if regression:
        return torch.tensor(y[:, None], dtype=torch.float32)
    if n_cls is not None and n_cls > 2:
        # one-hot → BCEWithLogitsLoss per class (OvR macro-AUROC)
        oh = np.zeros((len(y), n_cls), dtype=np.float32)
        oh[np.arange(len(y)), y.astype(int)] = 1.0
        return torch.tensor(oh, dtype=torch.float32)
    # binary → single sigmoid output
    return torch.tensor(y[:, None], dtype=torch.float32)


def _bootstrap_ci(y_true: np.ndarray, y_pred: np.ndarray,
                  subjects: np.ndarray, metric_fn, n_boot: int = 1000, seed: int = 0):
    """Subject-level bootstrap CI."""
    rng = np.random.default_rng(seed)
    from collections import defaultdict
    groups: dict[str, list[int]] = defaultdict(list)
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(
        description="PPG baseline linear probe (MERL-style head)")
    ap.add_argument("--model", required=True, choices=list(PPG_BASELINES))
    ap.add_argument("--dataset", required=True,
                    help="'pulselm' or a built-in dataset name")
    ap.add_argument("--task", required=True,
                    help="task key, e.g. wesad, bcg_sbp, dalia_hr, ...")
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
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)

    # ── Load dataset ──────────────────────────────────────────────────────────
    if args.dataset == "pulselm":
        d = _load_pulselm(args.task)
    elif args.dataset in _BUILTIN_PPG:
        d = _load_builtin(args.dataset, args.task)
    else:
        from .pulselm_datasets import PULSELM_TASKS
        if args.task in PULSELM_TASKS:
            d = _load_pulselm(args.task)
        else:
            raise ValueError(f"Unknown dataset {args.dataset!r}.")

    n_cls = getattr(d, "n_cls", None)

    # ── Load model ────────────────────────────────────────────────────────────
    model, feat_fn = load_ppg_fm(args.model, args.device)

    # ── Extract features once (frozen encoder) ────────────────────────────────
    print(f"[ppg] extracting features with {args.model} ...")
    with torch.no_grad():
        Xtr_np, ytr_np, str_ = extract_ppg_features(
            model, feat_fn, d.train, args.device, bs=args.batch_size_fm)
        Xva_np, yva_np, sva  = extract_ppg_features(
            model, feat_fn, d.val,   args.device, bs=args.batch_size_fm)
        Xte_np, yte_np, ste  = extract_ppg_features(
            model, feat_fn, d.test,  args.device, bs=args.batch_size_fm)

    # val / test tensors (fixed across seeds)
    Xva = _to_tensor(Xva_np, d.regression, None).float()  # features only, no label shape needed
    Xva_t = torch.tensor(Xva_np, dtype=torch.float32)
    yva_t = _to_tensor(yva_np, d.regression, n_cls)
    Xte_t = torch.tensor(Xte_np, dtype=torch.float32)
    yte_t = _to_tensor(yte_np, d.regression, n_cls)

    # ── Train linear head (single seed) ──────────────────────────────────────
    Xtr_t = torch.tensor(Xtr_np, dtype=torch.float32)
    ytr_t = _to_tensor(ytr_np, d.regression, n_cls)

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    pred = train_head(
        Xtr_t, ytr_t, Xva_t, yva_t, Xte_t, yte_t,
        regression=d.regression,
        device=args.device,
        epochs=args.epochs,
        lr=args.lr,
        wd=args.weight_decay,
        batch_size=args.batch_size,
        milestones=args.milestones,
        gamma=args.gamma,
    )

    # ── Bootstrap CI on test predictions ─────────────────────────────────────
    if d.regression:
        metric = "mae"
        value  = float(_mae(yte_np, pred))
        ci_lo, ci_hi = _bootstrap_ci(
            yte_np.ravel(), pred.ravel(), ste,
            lambda yt, yp: float(np.mean(np.abs(yt - yp))))
        metrics = {"mae": value}
    else:
        yte_oh = yte_t.numpy()
        metric = "macro_auroc"
        value  = float(_macro_auroc(yte_oh, pred))
        f1     = float(_max_f1(yte_oh, pred))
        ci_lo, ci_hi = _bootstrap_ci(
            yte_oh, pred, ste,
            lambda yt, yp: _macro_auroc(yt, yp))
        metrics = {"macro_auroc": value, "max_f1": f1}

    print(f"[{args.model}] {args.dataset}/{args.task}  "
          f"{metric}={value:.4f}  CI95=[{ci_lo:.4f},{ci_hi:.4f}]")

    # ── Write (single record, shot=1.0) ──────────────────────────────────────
    base = {
        "model":      args.model,
        "baseline":   args.model,
        "dataset":    args.dataset,
        "task":       args.task,
        "modality":   "ppg",
        "protocol":   "merl_head",
        "regression": d.regression,
        "level":      getattr(d, "level", "segment"),
    }
    record = [{
        "shot":     1.0,
        "metric":   metric,
        "value":    value,
        "ci_low":   ci_lo,
        "ci_high":  ci_hi,
        "n_train":  int(len(Xtr_np)),
        "n_test":   int(len(Xte_np)),
        "seed":     args.seed,
        "metrics":  metrics,
    }]
    dst = args.output or (
        f"runs/ppg/{args.model}_{args.dataset}_{args.task}/metrics.json")
    write_shots(dst, base, record)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
