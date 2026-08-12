
from __future__ import annotations

import csv
import json
import platform
import subprocess
import sys
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional

import yaml


def _git_state() -> dict:
    def _run(args):
        try:
            return subprocess.check_output(args, stderr=subprocess.DEVNULL).decode().strip()
        except Exception:
            return None

    return {
        "commit": _run(["git", "rev-parse", "HEAD"]),
        "branch": _run(["git", "rev-parse", "--abbrev-ref", "HEAD"]),
        "dirty": bool(_run(["git", "status", "--porcelain"])),
    }


def _environment() -> dict:
    env = {
        "python": sys.version,
        "platform": platform.platform(),
        "argv": sys.argv,
        "timestamp": datetime.utcnow().isoformat() + "Z",
    }
    for pkg in ("torch", "numpy", "scipy", "pandas", "sklearn"):
        try:
            mod = __import__(pkg)
            env[pkg] = getattr(mod, "__version__", "unknown")
        except Exception:
            env[pkg] = "absent"
    return env


class RunLogger:
    def __init__(self, run_dir: str | Path, resolved_config: Optional[dict] = None):
        self.dir = Path(run_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        (self.dir / "checkpoints").mkdir(exist_ok=True)
        self._history: List[Dict] = []
        self._history_keys: List[str] = []
        if resolved_config is not None:
            self.write_yaml("config_resolved.yaml", resolved_config)
        self.write_json("environment.json", _environment())
        self.write_json("git_state.json", _git_state())
        (self.dir / "command.txt").write_text(" ".join(sys.argv) + "\n")

    def write_json(self, name: str, obj) -> None:
        (self.dir / name).write_text(json.dumps(obj, indent=2, default=str))

    def write_yaml(self, name: str, obj) -> None:
        (self.dir / name).write_text(yaml.safe_dump(obj, sort_keys=False))

    def write_text(self, name: str, text: str) -> None:
        (self.dir / name).write_text(text)

    def log_step(self, record: Dict) -> None:
        self._history.append(record)
        for k in record:
            if k not in self._history_keys:
                self._history_keys.append(k)
        self._flush_history()

    def _flush_history(self) -> None:
        path = self.dir / "history.csv"
        with path.open("w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._history_keys)
            writer.writeheader()
            for row in self._history:
                writer.writerow(row)

    def finalize(self, metrics: Dict, summary_md: Optional[str] = None) -> None:
        self.write_json("metrics.json", metrics)
        path = self.dir / "metrics.csv"
        with path.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["metric", "value"])
            for k, v in metrics.items():
                writer.writerow([k, v])
        if summary_md is None:
            summary_md = self._default_summary(metrics)
        self.write_text("summary.md", summary_md)

    def _default_summary(self, metrics: Dict) -> str:
        lines = ["# Run summary", "", f"- run dir: `{self.dir}`", f"- steps logged: {len(self._history)}", "", "## Final metrics", ""]
        for k, v in metrics.items():
            lines.append(f"- **{k}**: {v}")
        return "\n".join(lines) + "\n"

    @property
    def checkpoint_dir(self) -> Path:
        return self.dir / "checkpoints"
