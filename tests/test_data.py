from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pa_parquet
import pytest

from mlwf.data import FIELDS, DataError, Panel, load_panel, synthetic_panel


def table(panel: Panel) -> pa.Table:
    """The panel as rows in the Bars contract, sorted by symbol."""
    n = len(panel)
    columns: dict[str, pa.Array] = {
        "ts": pa.array(list(panel.ts) * len(panel.symbols), pa.timestamp("us", tz="UTC")),
        "symbol": pa.array([s for s in panel.symbols for _ in range(n)]),
    }
    for name in FIELDS:
        columns[name] = pa.array(getattr(panel, name).T.ravel())
    return pa.table(columns)


@pytest.mark.parametrize("suffix", ["parquet", "csv"])
def test_contract_file_round_trip(panel: Panel, tmp_path: Path, suffix: str) -> None:
    path = tmp_path / f"bars.{suffix}"
    writer = pa_parquet.write_table if suffix == "parquet" else pa_csv.write_csv
    writer(table(panel), path)
    loaded = load_panel(path, panel.symbols)
    assert loaded.fingerprint() == panel.fingerprint()


def test_symbol_order_follows_the_request(panel: Panel, tmp_path: Path) -> None:
    path = tmp_path / "bars.parquet"
    pa_parquet.write_table(table(panel), path)
    loaded = load_panel(path, ["SYN2", "SYN0"])
    np.testing.assert_array_equal(loaded.close, panel.close[:, [2, 0]])


def test_missing_bar_is_refused(panel: Panel, tmp_path: Path) -> None:
    rows = table(panel)
    path = tmp_path / "bars.parquet"
    pa_parquet.write_table(pa.concat_tables([rows.slice(0, 10), rows.slice(11)]), path)
    with pytest.raises(DataError, match="SYN0"):
        load_panel(path, panel.symbols)


def test_duplicate_bar_is_refused(panel: Panel, tmp_path: Path) -> None:
    rows = table(panel)
    path = tmp_path / "bars.parquet"
    pa_parquet.write_table(pa.concat_tables([rows, rows.slice(5, 1)]), path)
    with pytest.raises(DataError, match="two bars"):
        load_panel(path, panel.symbols)


def test_session_dates_are_exchange_dates() -> None:
    """Winter sessions are stamped 05:00Z and summer sessions 04:00Z."""
    panel = synthetic_panel(sessions=200, symbols=1, signal=0, seed=0)
    assert panel.ts[0] == datetime(2015, 1, 1, 5, tzinfo=UTC)
    assert panel.ts[-1].hour == 4
    assert panel.sessions[0] == date(2015, 1, 1)
    assert all(day.weekday() < 5 for day in panel.sessions)


def test_before_is_exclusive(panel: Panel) -> None:
    cut = panel.before(panel.sessions[100])
    assert cut.sessions[-1] == panel.sessions[99]


def test_planted_signal_predicts_the_tradable_return() -> None:
    """Volume at t correlates with open t+1 -> t+2 when planted, and not when it is not."""

    def correlation(signal: float) -> float:
        p = synthetic_panel(sessions=5000, symbols=1, signal=signal, seed=3)
        move = np.diff(np.log(p.open[:, 0]))[1:]
        return float(np.corrcoef(np.log(p.volume[:-2, 0]), move)[0, 1])

    assert correlation(0.35) > 0.2
    assert abs(correlation(0.0)) < 0.05
