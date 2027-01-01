from __future__ import annotations

import copy
import json
from pathlib import Path

import pyarrow.parquet as pa_parquet
import pytest

from mlwf.cli import main
from mlwf.config import load_config
from mlwf.data import synthetic_panel
from mlwf.report import differences

from .test_data import table

ROOT = Path(__file__).parents[1]
CONFIGS = ROOT / "configs"
EXPECTED = ROOT / "results" / "synthetic"

SMALL = """
name = "small"
seed = 1
threads = 2
models = ["naive", "logistic"]
symbols = ["SYN0", "SYN1"]
horizon = 5
select_k = 4
embargo = 5
min_train = 200
dev = [2016-09-01, 2017-02-01]
final = [2017-02-01, 2017-08-01]
trials = 2
inner_folds = 1
inner_size = 60
spread_bps = 2.0
slippage_bps = 1.0
commission_bps = 0.5
cost_multipliers = [0.0, 1.0]
capital = 10000
block = 20
resamples = 200
alpha = 0.05
"""


@pytest.fixture(scope="module")
def demo(tmp_path_factory: pytest.TempPathFactory) -> Path:
    out = tmp_path_factory.mktemp("demo")
    assert main(["demo", "--configs", str(CONFIGS), "--out", str(out)]) == 0
    return out


def test_controls(demo: Path) -> None:
    """The planted signal is found by every model; without a signal none is claimed."""
    rows = {}
    for name in ("synthetic_positive", "synthetic_negative"):
        document = json.loads((demo / name / "dev.json").read_text())
        rows[name] = [row["verdict"] for row in document["evaluation"]["rows"]]
    assert rows["synthetic_positive"] == ["baseline"] + ["beats naive"] * 3
    assert "beats naive" not in rows["synthetic_negative"]
    assert "Negative result" in (demo / "synthetic_negative" / "dev.md").read_text()


def test_second_run_is_byte_identical(demo: Path, tmp_path: Path) -> None:
    """Also checks the committed results table against this run."""
    arguments = ["demo", "--configs", str(CONFIGS), "--out", str(tmp_path)]
    assert main([*arguments, "--check", str(EXPECTED)]) == 0
    for path in sorted(demo.glob("*/dev.*")):
        assert (tmp_path / path.relative_to(demo)).read_bytes() == path.read_bytes()


def test_check_finds_differences() -> None:
    expected = json.loads((EXPECTED / "synthetic_positive" / "dev.json").read_text())
    assert differences(expected, expected) == []
    changed = copy.deepcopy(expected)
    changed["evaluation"]["rows"][1]["log_loss"] += 0.01
    changed["evaluation"]["rows"][2]["verdict"] = "no evidence"
    assert len(differences(changed, expected)) == 2


def test_run_keeps_the_final_period_closed(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    config, bars, out = tmp_path / "c.toml", tmp_path / "bars.parquet", tmp_path / "out"
    config.write_text(SMALL)
    panel = synthetic_panel(sessions=700, symbols=2, signal=0.3, seed=1)
    pa_parquet.write_table(table(panel), bars)
    command = ["run", str(config), "--bars", str(bars), "--out", str(out)]

    assert main(command) == 0
    assert (out / "dev.json").exists()
    assert not (out / "final.json").exists()
    dev = json.loads((out / "dev.json").read_text())
    final_start = load_config(config).final[0]
    assert dev["data_sha256"] == panel.before(final_start).fingerprint()

    for _ in range(2):
        assert main([*command, "--open-final"]) == 0
    assert "Earlier openings in this log: 1" in capsys.readouterr().out
    log = [json.loads(line) for line in (out / "run_log.jsonl").read_text().splitlines()]
    assert [(r["event"], r["phase"]) for r in log] == [
        ("start", "dev"),
        ("done", "dev"),
        ("start", "final"),
        ("done", "final"),
        ("start", "final"),
        ("done", "final"),
    ]
    assert log[1]["variants"] == 2  # two logistic trials; the baseline has nothing to tune


@pytest.mark.parametrize(
    ("old", "new", "message"),
    [
        ("seed = 1", "sede = 1", "unknown keys"),
        ('"naive", "logistic"', '"logistic"', "must start with 'naive'"),
        ("final = [2017-02-01", "final = [2017-01-01", "after the development period"),
        ("block = 20", "block = 3", "at least as long"),
    ],
)
def test_bad_config_is_refused(tmp_path: Path, old: str, new: str, message: str) -> None:
    path = tmp_path / "c.toml"
    path.write_text(SMALL.replace(old, new))
    with pytest.raises(ValueError, match=message):
        load_config(path)
