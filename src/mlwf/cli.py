"""Command line: ``mlwf demo`` (synthetic, offline) and ``mlwf run`` (your own bars)."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from mlwf.config import Config, load_config
from mlwf.data import Panel, load_panel, synthetic_panel
from mlwf.evaluate import evaluate
from mlwf.report import differences, to_json, to_markdown
from mlwf.runlog import RunLog, code_state, environment
from mlwf.walkforward import predict

CONTROLS = {"synthetic_positive": True, "synthetic_negative": False}


def run_phase(config: Config, panel: Panel, phase: str, out: Path, log: RunLog) -> bool:
    """Predict, evaluate, write ``<phase>.json`` and ``<phase>.md``. True if a model wins."""
    boundaries = config.final if phase == "final" else config.dev
    panel = panel.before(boundaries[-1])
    if panel.sessions[0] >= boundaries[0]:
        raise ValueError("the bars start too late for this configuration")
    fingerprint = panel.fingerprint()
    log.add("start", config, phase, data_sha256=fingerprint, **code_state(), env=environment())
    predictions = predict(panel, boundaries, config)
    evaluation = evaluate(panel, predictions, config)
    log.add(
        "done",
        config,
        phase,
        variants=predictions.variants,
        positive=evaluation.positive,
        verdicts={row.model: row.verdict for row in evaluation.rows},
    )
    out.mkdir(parents=True, exist_ok=True)
    document = to_json(config, phase, fingerprint, predictions, evaluation)
    (out / f"{phase}.json").write_text(document, encoding="utf-8")
    text = to_markdown(config, phase, predictions, evaluation)
    (out / f"{phase}.md").write_text(text, encoding="utf-8")
    print(text)
    return evaluation.positive


def demo(configs: Path, out: Path, expected: Path | None) -> int:
    """Both synthetic controls. Fails if one gives the wrong answer or differs from ``expected``."""
    problems = []
    for name, should_win in CONTROLS.items():
        config = load_config(configs / f"{name}.toml")
        if config.synthetic is None:
            raise ValueError(f"{name} must use synthetic data")
        s = config.synthetic
        panel = synthetic_panel(
            sessions=s.sessions, symbols=s.symbols, signal=s.signal, seed=s.seed
        )
        won = run_phase(config, panel, "dev", out / name, RunLog(out / "run_log.jsonl"))
        if won != should_win:
            problems.append(f"{name}: the control gave the wrong answer")
        if expected is not None:
            actual = json.loads((out / name / "dev.json").read_text(encoding="utf-8"))
            reference = json.loads((expected / name / "dev.json").read_text(encoding="utf-8"))
            problems += [f"{name}: {text}" for text in differences(actual, reference)]
    for problem in problems:
        print(f"FAILED {problem}", file=sys.stderr)
    if not problems:
        print("Both controls gave the expected answer.")
        if expected is not None:
            print(f"The results match {expected} within the tolerances in report.py.")
    return 1 if problems else 0


def run(config_path: Path, bars: Path, out: Path, open_final: bool) -> int:
    config = load_config(config_path)
    if not config.symbols:
        raise ValueError("this configuration uses synthetic data; run 'mlwf demo'")
    panel = load_panel(bars, config.symbols)
    log = RunLog(out / "run_log.jsonl")
    if open_final:
        if not config.final:
            raise ValueError("this configuration has no final test")
        earlier = log.final_openings(config.name)
        print(f"Opening the final test. Earlier openings in this log: {earlier}.\n")
        run_phase(config, panel, "final", out, log)
    else:
        run_phase(config, panel, "dev", out, log)
    return 0


def main(arguments: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mlwf", description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)

    p = commands.add_parser("demo", help="run both synthetic controls, offline")
    p.add_argument("--configs", type=Path, default=Path("configs"))
    p.add_argument("--out", type=Path, default=Path("out/demo"))
    p.add_argument("--check", type=Path, metavar="DIR", help="compare with results in DIR")

    p = commands.add_parser("run", help="run an experiment on a Bars contract file")
    p.add_argument("config", type=Path)
    p.add_argument("--bars", type=Path, required=True, help=".parquet or .csv")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--open-final", action="store_true", help="run the final test period instead (logged)"
    )

    options = parser.parse_args(arguments)
    try:
        if options.command == "demo":
            return demo(options.configs, options.out, options.check)
        return run(options.config, options.bars, options.out, options.open_final)
    except (ValueError, OSError) as error:
        print(f"error: {error}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    sys.exit(main())
