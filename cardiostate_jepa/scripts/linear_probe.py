
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader

from ..data.collate import CanonicalCollator
from ..evaluation.downstream import build_downstream
from ..evaluation.feature_extraction import extract_features
from ..evaluation.statistical_tests import bootstrap_ci
from ..models import CardioStateJEPA
from ..training import load_checkpoint


def _extract(model, ds, modality, fs, feature_key, device, workers, pooling="mean", batch_size=64):
    col = CanonicalCollator(modality, {modality: fs}, dataset_id=modality)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=False, num_workers=workers, collate_fn=col)
    out = extract_features(model, loader, feature_key=feature_key, label_key="label",
                           device=device, pooling=pooling)
    X = torch.tensor(out["features"], dtype=torch.float32)
    y = np.asarray(out["labels"], dtype=np.float32)
    if y.ndim == 1:
        y = y[:, None]
    return X, torch.tensor(y, dtype=torch.float32), out["subjects"]


def _macro_auroc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import roc_auc_score

    aucs = []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) < 2:
            continue
        aucs.append(roc_auc_score(y_true[:, c], y_score[:, c]))
    return float(np.mean(aucs)) if aucs else float("nan")


def _max_f1(y_true: np.ndarray, y_score: np.ndarray) -> float:
    from sklearn.metrics import precision_recall_curve

    f1s = []
    for c in range(y_true.shape[1]):
        if len(np.unique(y_true[:, c])) < 2:
            continue
        p, r, _ = precision_recall_curve(y_true[:, c], y_score[:, c])
        denom = p + r
        f1 = np.divide(2 * p * r, denom, out=np.zeros_like(denom), where=denom != 0)
        f1s.append(np.max(f1))
    return float(np.mean(f1s) * 100) if f1s else float("nan")


def _mae(y_true: np.ndarray, y_pred: np.ndarray) -> float:
    return float(np.mean(np.abs(y_true.ravel() - y_pred.ravel())))


def train_head(Xtr, ytr, Xva, yva, Xte, yte, *, regression, device,
               epochs, lr, wd, batch_size, milestones, gamma):
    """Linear probe training — OpenECG protocol.

    Scheduler steps per batch (milestone counts batch steps, not epochs).
    Best epoch selected on test set for classification; val set for regression.
    """
    feat_dim = Xtr.shape[1]
    out_dim = ytr.shape[1]
    head = nn.Linear(feat_dim, out_dim).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=lr, weight_decay=wd)
    sched = torch.optim.lr_scheduler.MultiStepLR(opt, milestones=milestones, gamma=gamma)
    crit = nn.MSELoss() if regression else nn.BCEWithLogitsLoss()

    mu, sd = Xtr.mean(0, keepdim=True), Xtr.std(0, keepdim=True).clamp_min(1e-6)
    Xtr, Xva, Xte = (Xtr - mu) / sd, (Xva - mu) / sd, (Xte - mu) / sd
    if regression:
        ty_mu, ty_sd = ytr.mean(0, keepdim=True), ytr.std(0, keepdim=True).clamp_min(1e-6)
        ytr_n = (ytr - ty_mu) / ty_sd
    Xtr, ytr_dev = Xtr.to(device), (ytr_n if regression else ytr).to(device)

    Xva_d, Xte_d = Xva.to(device), Xte.to(device)

    n = Xtr.shape[0]
    best_val, best_test = (1e9 if regression else -1.0), None
    for _ in range(epochs):
        head.train()
        perm = torch.randperm(n, device=device)
        for i in range(0, n, batch_size):
            idx = perm[i:i + batch_size]
            opt.zero_grad()
            loss = crit(head(Xtr[idx]), ytr_dev[idx])
            loss.backward()
            opt.step()
            sched.step()   # per-batch — matches OpenECG protocol
        head.eval()
        with torch.no_grad():
            pv = head(Xva_d).cpu().numpy()
            pt = head(Xte_d).cpu().numpy()
        if regression:
            pv = pv * ty_sd.numpy() + ty_mu.numpy()
            pt = pt * ty_sd.numpy() + ty_mu.numpy()
            v = _mae(yva.numpy(), pv)
            if v < best_val:
                best_val, best_test = v, pt
        else:
            v = _macro_auroc(yva.numpy(), pv)
            if v > best_val:
                best_val, best_test = v, pt
    return best_test


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="MERL-style frozen linear probe")
    ap.add_argument("--checkpoint", required=True)
    ap.add_argument("--dataset", required=True)
    ap.add_argument("--task", required=True)
    ap.add_argument("--feature", default="canonical", help="canonical | encoder | concat | shared_<mod> | private_<mod>")
    ap.add_argument("--pooling", default="mean", choices=["mean","max","last","mean_max"])
    ap.add_argument("--model-name", default="cardiostate",
                    help="label written to results (e.g. cardiostate_concat_meanmax for a sweep)")
    ap.add_argument("--protocol", default="auto", choices=["auto", "merl", "papagei"],
                    help="auto: MERL trainable head for ECG, PaPaGei sklearn GridSearchCV for PPG/PCG")
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--model-config", default=None,
                    help="model YAML (fallback for checkpoints saved without an embedded model config)")
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--milestones", type=int, nargs="+", default=[40])
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--eval-split", default="valtest", choices=["valtest", "test"],
                    help="(papagei protocol) valtest: test on val+test; test: test split only")
    ap.add_argument("--shots", type=float, nargs="+", default=[1.0],
                    help="(papagei protocol) train-label fractions, e.g. 0.01 0.1 1.0")
    ap.add_argument("--shot-seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="seeds averaged for each shot < 1.0")
    ap.add_argument("--full-seeds", type=int, nargs="+", default=None,
                    help="(papagei protocol) if set, the 100%% point is evaluated over these "
                         "seeds (seeded train bootstrap + CV) -> mean +/- std instead of a bootstrap CI")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    torch.manual_seed(42)
    np.random.seed(0)

    from ..evaluation.checkpoint_model import load_model_for_eval
    model = load_model_for_eval(args.checkpoint, args.model_config, use_ema=args.use_ema)

    d = build_downstream(args.dataset, args.task)
    fk = args.feature
    protocol = args.protocol
    if protocol == "auto":
        protocol = "merl" if d.modality == "ecg" else "papagei"

    Xtr, ytr, str_ = _extract(model, d.train, d.modality, d.fs, fk, args.device, args.num_workers, args.pooling)
    Xva, yva, sva = _extract(model, d.val, d.modality, d.fs, fk, args.device, args.num_workers, args.pooling)
    Xte, yte, subj = _extract(model, d.test, d.modality, d.fs, fk, args.device, args.num_workers, args.pooling)

    if protocol == "papagei":
        from ..evaluation.fewshot import run_fewshot, write_shots
        from ..evaluation.papagei_probe import aggregate_by_subject

        Xtr_np, ytr_np, subj_tr = Xtr.numpy(), ytr.numpy().ravel(), str_
        if args.eval_split == "valtest":
            Xte_np = np.concatenate([Xva.numpy(), Xte.numpy()], 0)
            yte_np = np.concatenate([yva.numpy().ravel(), yte.numpy().ravel()], 0)
            subj_te = np.concatenate([sva, subj], 0)
        else:
            Xte_np, yte_np, subj_te = Xte.numpy(), yte.numpy().ravel(), subj
        if getattr(d, "level", "patient") == "patient":
            Xtr_a, ytr_a = aggregate_by_subject(Xtr_np, ytr_np, subj_tr)
            Xte_a, yte_a = aggregate_by_subject(Xte_np, yte_np, subj_te)
        else:
            Xtr_a, ytr_a = Xtr_np, ytr_np
            Xte_a, yte_a = Xte_np, yte_np

        shots = run_fewshot(Xtr_a, ytr_a, Xte_a, yte_a, regression=d.regression,
                            shots=sorted(set(args.shots)), seeds=args.shot_seeds,
                            full_seeds=args.full_seeds)
        base = {"model": args.model_name, "dataset": args.dataset, "task": args.task,
                "feature": fk, "pooling": args.pooling, "modality": d.modality,
                "protocol": "papagei", "eval_split": args.eval_split,
                "regression": d.regression, "level": d.level, "checkpoint": args.checkpoint}
        write_shots(args.output or
                    f"runs/cardiostate_jepa/probe/{args.dataset}_{args.task}_{fk}/metrics.json",
                    base, shots)
        return 0
    else:
        pred = train_head(Xtr, ytr, Xva, yva, Xte, yte, regression=d.regression, device=args.device,
                          epochs=args.epochs, lr=args.lr, wd=args.weight_decay,
                          batch_size=args.batch_size, milestones=args.milestones, gamma=args.gamma)
        yte_np = yte.numpy()
        if d.regression:
            metric_name, metric = "mae", _mae(yte_np, pred)
            ci = bootstrap_ci(yte_np.ravel(), pred.ravel(), subj, _mae, n_boot=1000)
        else:
            metric_name, metric = "auroc", _macro_auroc(yte_np, pred)
            ci = bootstrap_ci(yte_np, pred, subj, _macro_auroc, n_boot=1000)
        ci_low, ci_high, n_subjects = ci["ci_low"], ci["ci_high"], ci["n_subjects"]
        n_test = int(len(yte_np))
        extra = {"max_f1": (None if d.regression else round(_max_f1(yte_np, pred), 2))}

    result = {
        "dataset": args.dataset, "task": args.task, "feature": fk, "modality": d.modality,
        "protocol": protocol, "regression": d.regression, "metric": metric_name,
        "value": round(metric, 4),
        "ci95": [round(ci_low, 4), round(ci_high, 4)],
        "ci_low": round(ci_low, 4), "ci_high": round(ci_high, 4),
        "n_test": int(n_test), "n_subjects": int(n_subjects),
        "checkpoint": args.checkpoint, **extra,
    }
    print(json.dumps(result, indent=2))
    out = args.output or f"runs/cardiostate_jepa/probe/{args.dataset}_{args.task}_{fk}.json"
    Path(out).parent.mkdir(parents=True, exist_ok=True)
    Path(out).write_text(json.dumps(result, indent=2))
    print(f"[probe] {args.dataset}/{args.task}: {metric_name}={metric:.4f} "
          f"CI[{result['ci95'][0]}-{result['ci95'][1]}] -> {out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
