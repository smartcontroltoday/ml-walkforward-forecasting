"""How often does the verdict claim a result, for a given strength of the planted signal?

Repeats the synthetic experiment with many data seeds. Signal 0 measures the false positive rate;
the other rows show how strong a signal has to be before this amount of data reveals it.

    uv run python scripts/calibrate.py --seeds 30 --out results/calibration.md
"""

from __future__ import annotations

import argparse
from collections import Counter
from pathlib import Path

from mlwf.config import load_config
from mlwf.data import synthetic_panel
from mlwf.evaluate import BEATS, evaluate
from mlwf.walkforward import predict


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=Path("configs/synthetic_negative.toml"))
    parser.add_argument("--signals", type=float, nargs="+", default=[0.0, 0.1, 0.2, 0.3])
    parser.add_argument("--seeds", type=int, default=30)
    parser.add_argument("--out", type=Path, default=Path("out/calibration.md"))
    options = parser.parse_args()

    config = load_config(options.config)
    if config.synthetic is None:
        raise SystemExit("the configuration must use synthetic data")
    names = config.models[1:]
    lines = [
        f"`beats naive` verdicts in {options.seeds} data sets per row, seeds 1000 and up.",
        "",
        "| Signal | " + " | ".join(names) + " | any model |",
        "|" + " --- |" * (len(names) + 2),
    ]
    for signal in options.signals:
        wins: Counter[str] = Counter()
        for seed in range(1000, 1000 + options.seeds):
            panel = synthetic_panel(
                sessions=config.synthetic.sessions,
                symbols=config.synthetic.symbols,
                signal=signal,
                seed=seed,
            ).before(config.dev[-1])
            result = evaluate(panel, predict(panel, config.dev, config), config)
            wins.update(row.model for row in result.rows if row.verdict == BEATS)
            wins["any"] += result.positive
        lines.append(
            f"| {signal:g} | " + " | ".join(str(wins[name]) for name in (*names, "any")) + " |"
        )
        print(lines[-1], flush=True)
    options.out.parent.mkdir(parents=True, exist_ok=True)
    options.out.write_text("\n".join(lines) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
