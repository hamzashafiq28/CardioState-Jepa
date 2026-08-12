
from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List

import csv


def _latex_escape(s: str) -> str:
    return str(s).replace("_", r"\_").replace("%", r"\%").replace("&", r"\&")


def collect_run_metrics(runs_root: str | Path) -> List[Dict]:
    runs_root = Path(runs_root)
    rows: List[Dict] = []
    for mp in runs_root.rglob("metrics.json"):
        try:
            metrics = json.loads(mp.read_text())
        except Exception:
            continue
        row = {"run": str(mp.parent.relative_to(runs_root))}
        row.update({k: v for k, v in metrics.items() if isinstance(v, (int, float, str))})
        rows.append(row)
    return rows


def to_markdown_table(rows: List[Dict], columns: List[str] | None = None) -> str:
    if not rows:
        return "_(no results)_\n"
    columns = columns or sorted({k for r in rows for k in r})
    lines = ["| " + " | ".join(columns) + " |", "| " + " | ".join("---" for _ in columns) + " |"]
    for r in rows:
        lines.append("| " + " | ".join(str(r.get(c, "")) for c in columns) + " |")
    return "\n".join(lines) + "\n"


def to_latex_table(rows: List[Dict], columns: List[str] | None = None, caption: str = "Results") -> str:
    if not rows:
        return "% no results\n"
    columns = columns or sorted({k for r in rows for k in r})
    out = [r"\begin{table}[t]", r"\centering", r"\begin{tabular}{" + "l" * len(columns) + "}", r"\toprule"]
    out.append(" & ".join(_latex_escape(c) for c in columns) + r" \\")
    out.append(r"\midrule")
    for r in rows:
        out.append(" & ".join(_latex_escape(r.get(c, "")) for c in columns) + r" \\")
    out += [r"\bottomrule", r"\end{tabular}", rf"\caption{{{_latex_escape(caption)}}}", r"\end{table}"]
    return "\n".join(out) + "\n"


def write_csv(rows: List[Dict], path: str | Path) -> None:
    if not rows:
        Path(path).write_text("")
        return
    cols = sorted({k for r in rows for k in r})
    with open(path, "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def aggregate(runs_root: str | Path, out_dir: str | Path) -> Dict[str, str]:
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    rows = collect_run_metrics(runs_root)
    (out_dir / "aggregate_metrics.md").write_text(to_markdown_table(rows))
    (out_dir / "aggregate_metrics.tex").write_text(to_latex_table(rows))
    write_csv(rows, out_dir / "aggregate_metrics.csv")
    return {"n_runs": str(len(rows)), "out_dir": str(out_dir)}
