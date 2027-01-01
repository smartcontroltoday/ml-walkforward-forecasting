"""Append-only log of runs. A run is logged when it starts, so abandoned runs are counted too."""

from __future__ import annotations

import json
import platform
import subprocess
from datetime import UTC, datetime
from importlib.metadata import version
from pathlib import Path
from typing import Any

from mlwf.config import Config


def _git(*arguments: str) -> str | None:
    try:
        done = subprocess.run(["git", *arguments], capture_output=True, text=True, check=True)
    except (OSError, subprocess.CalledProcessError):
        return None
    return done.stdout.strip()


def code_state() -> dict[str, Any]:
    """Commit, and whether code, configuration or the spec differ from it."""
    changes = _git("status", "--porcelain", "--", "src", "configs", "docs", "uv.lock")
    return {"commit": _git("rev-parse", "HEAD"), "clean": None if changes is None else not changes}


class RunLog:
    def __init__(self, path: Path) -> None:
        self.path = path

    def records(self) -> list[dict[str, Any]]:
        if not self.path.exists():
            return []
        return [json.loads(line) for line in self.path.read_text(encoding="utf-8").splitlines()]

    def add(self, event: str, config: Config, phase: str, **details: Any) -> None:
        record = {
            "time": datetime.now(UTC).isoformat(timespec="seconds"),
            "event": event,
            "experiment": config.name,
            "phase": phase,
            "config_sha256": config.sha256,
            **details,
        }
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self.path.open("a", encoding="utf-8") as file:
            file.write(json.dumps(record) + "\n")

    def final_openings(self, experiment: str) -> int:
        return sum(
            r["event"] == "start" and r["phase"] == "final" and r["experiment"] == experiment
            for r in self.records()
        )


def environment() -> dict[str, str]:
    names = ("numpy", "lightgbm", "torch", "optuna", "honest-backtester")
    return {
        "platform": f"{platform.system()}-{platform.machine()}",
        "python": platform.python_version(),
        **{name: version(name) for name in names},
    }
