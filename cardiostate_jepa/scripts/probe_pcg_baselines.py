
from __future__ import annotations

import argparse

import numpy as np
import torch

from ..evaluation.downstream import build_downstream
from ..evaluation.fewshot import run_fewshot, write_shots


class _TruncView:
    """Dataset view that cuts item['ecg'] (the signal slot) to the first n samples."""

    def __init__(self, ds, n: int):
        self.ds = ds
        self.n = int(n)

    def __len__(self) -> int:
        return len(self.ds)

    def __getitem__(self, i: int) -> dict:
        it = dict(self.ds[i])
        it["ecg"] = it["ecg"][..., :self.n]
        return it


def _cardiostate_features(args, d):
    from ..evaluation.checkpoint_model import load_model_for_eval
    from .linear_probe import _extract

    model = load_model_for_eval(args.checkpoint, args.model_config, use_ema=args.use_ema)

    def ex(split):
        X, y, s = _extract(model, split, d.modality, d.fs, args.feature, args.device,
                           args.num_workers, args.pooling, batch_size=args.batch_size)
        return X.numpy(), y.numpy().ravel(), s
    return ex(d.train), ex(d.val), ex(d.test)


def _linear_head_probe(feats, seeds, args, regression: bool) -> dict:
    from .linear_probe import _macro_auroc, _max_f1, train_head

    (Xtr, ytr, _), (Xva, yva, _), (Xte, yte, _) = feats

    def T(x):
        return torch.tensor(np.asarray(x), dtype=torch.float32)

    Xtr_t, Xva_t, Xte_t = T(Xtr), T(Xva), T(Xte)
    ytr_t, yva_t, yte_t = T(ytr).reshape(-1, 1), T(yva).reshape(-1, 1), T(yte).reshape(-1, 1)
    yte_np = yte_t.numpy()
    per_metric: dict[str, list] = {}
    for sd in seeds:
        torch.manual_seed(sd); np.random.seed(sd)
        pred = train_head(Xtr_t, ytr_t, Xva_t, yva_t, Xte_t, yte_t, regression=regression,
                          device=args.device, epochs=args.epochs, lr=args.lr,
                          wd=args.weight_decay, batch_size=args.head_batch_size,
                          milestones=args.milestones, gamma=args.gamma)
        if regression:
            from ..evaluation.metrics import regression_metrics
            m = regression_metrics(yte_np.ravel(), np.asarray(pred).ravel())
            for k, v in m.items():
                if v is not None and np.isfinite(v):
                    per_metric.setdefault(k, []).append(float(v))
        else:
            per_metric.setdefault("auroc", []).append(_macro_auroc(yte_np, pred))
            per_metric.setdefault("max_f1", []).append(_max_f1(yte_np, pred))
    headline = "mae" if regression else "auroc"
    vals = per_metric.get(headline, [float("nan")])
    return {"shot": 1.0, "metric": headline, "value": float(np.mean(vals)), "std": float(np.std(vals)),
            "ci_low": None, "ci_high": None, "n_train": int(len(ytr)), "n_test": int(len(yte)),
            "n_seeds": len(seeds),
            "metrics": {k: float(np.mean(v)) for k, v in per_metric.items()},
            "metrics_std": {k: float(np.std(v)) for k, v in per_metric.items()},
            "seed_values": [round(v, 4) for v in vals]}


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description="PCG probe: CardioState-JEPA frozen encoder (mean+/-std)")
    ap.add_argument("--model", default="cardiostate", choices=["cardiostate"])
    ap.add_argument("--dataset", default="circor")
    ap.add_argument("--task", default="murmur", help="murmur (Present vs Absent) | outcome")
    ap.add_argument("--full-seeds", type=int, nargs="+", default=[0, 1, 2],
                    help="100%%-data seeds (train bootstrap) -> mean +/- std")
    ap.add_argument("--model-name", default=None)
    ap.add_argument("--checkpoint", default=None)
    ap.add_argument("--model-config", default="cardiostate_jepa/configs/model/cardiostate.yaml")
    ap.add_argument("--feature", default="encoder", help="(cardiostate) encoder | private | concat | shared")
    ap.add_argument("--pooling", default="mean", choices=["mean", "max", "last", "mean_max"])
    ap.add_argument("--use-ema", action="store_true")
    ap.add_argument("--batch-size", type=int, default=16, help="audio feature-extraction batch")
    ap.add_argument("--num-workers", type=int, default=8)
    ap.add_argument("--head", default="linear", choices=["linear", "sklearn"])
    ap.add_argument("--epochs", type=int, default=100)
    ap.add_argument("--lr", type=float, default=0.3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--head-batch-size", type=int, default=256)
    ap.add_argument("--milestones", type=int, nargs="+", default=[40])
    ap.add_argument("--gamma", type=float, default=0.1)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    ap.add_argument("--seconds", type=float, default=None,
                    help="truncate each PCG window to this many seconds (input-length ablation)")
    ap.add_argument("--output", default=None)
    args = ap.parse_args(argv)
    if args.model == "cardiostate" and not args.checkpoint:
        ap.error("--checkpoint is required when --model cardiostate")

    d = build_downstream(args.dataset, args.task)
    if d.modality != "pcg":
        ap.error(f"{args.dataset}/{args.task} is modality {d.modality!r}; this probe is PCG-only")

    if args.seconds:                       # input-length ablation (variable-length stem)
        n = int(round(args.seconds * d.fs))
        d.train, d.val, d.test = (_TruncView(d.train, n), _TruncView(d.val, n), _TruncView(d.test, n))
        print(f"[pcg-trunc] cutting PCG to {args.seconds:g}s = {n} samples @ {d.fs:g}Hz", flush=True)

    feats = _cardiostate_features(args, d)

    if args.head == "linear":
        shots = [_linear_head_probe(feats, args.full_seeds, args, d.regression)]
    else:
        (Xtr, ytr, _), _val, (Xte, yte, _) = feats
        shots = run_fewshot(Xtr, ytr, Xte, yte, regression=d.regression,
                            shots=[1.0], seeds=args.full_seeds, full_seeds=args.full_seeds)
    name = args.model_name or (
        f"cardiostate_{args.feature}" if args.model == "cardiostate" else args.model)
    base = {"model": name, "baseline": (None if args.model == "cardiostate" else args.model),
            "dataset": args.dataset, "task": args.task,
            "feature": (args.feature if args.model == "cardiostate" else "audio"),
            "pooling": (args.pooling if args.model == "cardiostate" else "native"),
            "modality": "pcg", "protocol": f"linear_probe_{args.head}", "regression": d.regression,
            "level": "recording", "checkpoint": args.checkpoint}
    dst = args.output or (f"runs/cardiostate_jepa/evaluation/pcg_baselines/"
                          f"{name}_{args.dataset}_{args.task}/metrics.json")
    write_shots(dst, base, shots)
    r = shots[0]
    mk = r.get("metric", "auroc")
    v = r.get("value", float("nan"))
    sd = r.get("std")
    print(f"[pcg-probe] {name} {args.dataset}/{args.task}: {mk}={v:.4f}"
          f"{'±%.4f' % sd if sd is not None else ''} (n_test={r.get('n_test')}, seeds={args.full_seeds})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
