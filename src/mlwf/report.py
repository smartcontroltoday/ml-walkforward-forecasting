"""Results as JSON (exact), Markdown (for people), and a comparison of two result files."""

from __future__ import annotations

import json
from dataclasses import asdict
from typing import Any

from mlwf.config import Config
from mlwf.evaluate import Evaluation, Interval
from mlwf.walkforward import Predictions


def to_json(config: Config, phase: str, fingerprint: str, p: Predictions, e: Evaluation) -> str:
    """No timestamps or versions in here, so equal runs give equal bytes."""
    document = {
        "experiment": config.name,
        "phase": phase,
        "config_sha256": config.sha256,
        "data_sha256": fingerprint,
        "variants": p.variants,
        "positive": e.positive,
        "evaluation": asdict(e),
        "folds": [asdict(fold) for fold in p.folds],
    }
    return json.dumps(document, indent=2, default=str) + "\n"


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _interval(value: Interval | None, scale: float = 1.0, digits: int = 4) -> str:
    if value is None:
        return "-"
    low, high = value.low * scale, value.high * scale
    return f"{value.estimate * scale:+.{digits}f} [{low:+.{digits}f}, {high:+.{digits}f}]"


def _table(header: list[str], lines: list[list[str]]) -> str:
    rows = [header, ["---"] * len(header), *lines]
    return "\n".join("| " + " | ".join(row) + " |" for row in rows)


def conclusion(e: Evaluation) -> str:
    """One sentence that follows from the verdicts and from nothing else."""
    winners = [row.model for row in e.rows if row.verdict == "beats naive"]
    if winners:
        return f"Positive result: {', '.join(winners)} beat the naive baseline after costs."
    return "Negative result: no model beat the naive baseline after costs."


def to_markdown(config: Config, phase: str, p: Predictions, e: Evaluation) -> str:
    level = 100 * (1 - config.alpha / (len(config.models) - 1))
    first, last = p.folds[0].test_first, p.folds[-1].test_last
    forecast = _table(
        ["Model", "Log loss", "Brier", "AUC", "Accuracy", f"Gain over naive, {level:.1f}% CI"],
        [
            [
                r.model,
                f"{r.log_loss:.4f}",
                f"{r.brier:.4f}",
                f"{r.auc:.3f}",
                _percent(r.accuracy),
                _interval(r.log_loss_gain),
            ]
            for r in e.rows
        ],
    )
    money = _table(
        [
            "Model",
            "Net return p.a.",
            "Sharpe",
            "Max drawdown",
            "Exposure",
            "Trades",
            "Costs p.a.",
            f"Net gain over naive, % p.a., {level:.1f}% CI",
            "Verdict",
        ],
        [
            [
                r.model,
                _percent(r.net_return),
                "-" if r.sharpe is None else f"{r.sharpe:.2f}",
                _percent(r.max_drawdown),
                _percent(r.exposure),
                str(r.trades),
                f"{100 * r.cost_per_year:.2f}%",
                _interval(r.return_gain, 100, 1),
                r.verdict,
            ]
            for r in e.rows
        ],
    )
    costs = _table(
        ["Net return p.a. at costs x", *(f"{m:g}" for m in config.cost_multipliers)],
        [[name, *(_percent(v) for v in values)] for name, values in e.cost_sensitivity.items()],
    )
    return (
        "\n\n".join(
            [
                f"### {config.name}, {phase}",
                f"Decisions {first} to {last}, {e.sessions} sessions with a known label, "
                f"{_percent(e.up_share)} of labels are up. "
                f"{p.variants} model variants were fitted for tuning. "
                f"Buy and hold: {_percent(e.buy_and_hold_return)} p.a. after costs.",
                forecast,
                money,
                costs,
                f"**{conclusion(e)}**",
            ]
        )
        + "\n"
    )


# Absolute tolerances for a comparison across platforms: (log loss, annual returns).
# The naive and logistic models involve no multithreaded or float32 arithmetic.
TOLERANCE = {
    "naive": (1e-9, 1e-9),
    "logistic": (1e-6, 1e-3),
    "lightgbm": (5e-3, 3e-2),
    "mlp": (5e-3, 3e-2),
}


def differences(actual: dict[str, Any], expected: dict[str, Any]) -> list[str]:
    """Compare two result files of the same config. Verdicts must be equal, numbers close."""
    found = [
        f"{key}: {actual[key]} != {expected[key]}"
        for key in ("experiment", "phase", "config_sha256", "variants", "positive")
        if actual[key] != expected[key]
    ]
    pairs = zip(actual["evaluation"]["rows"], expected["evaluation"]["rows"], strict=True)
    for a, b in pairs:
        name = b["model"]
        loss_tolerance, return_tolerance = TOLERANCE[name]
        if (a["model"], a["verdict"]) != (name, b["verdict"]):
            found.append(f"{name}: verdict {a['verdict']} != {b['verdict']}")
        if abs(a["log_loss"] - b["log_loss"]) > loss_tolerance:
            found.append(f"{name}: log loss {a['log_loss']} != {b['log_loss']}")
        if abs(a["net_return"] - b["net_return"]) > return_tolerance:
            found.append(f"{name}: net return {a['net_return']} != {b['net_return']}")
    return found
