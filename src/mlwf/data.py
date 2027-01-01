"""Aligned daily bars for several symbols, loaded from the Bars contract or generated.

Prices here are floats: this is vectorised research code. The cost-aware evaluation converts them
to ``Decimal`` before any position or cash is computed (see ``backtest.py``).
"""

from __future__ import annotations

import hashlib
from collections.abc import Sequence
from dataclasses import dataclass, replace
from datetime import UTC, date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pyarrow as pa
import pyarrow.csv as pa_csv
import pyarrow.parquet as pa_parquet
from numpy.typing import NDArray

Floats = NDArray[np.float64]
FIELDS = ("open", "high", "low", "close", "volume")
EXCHANGE = ZoneInfo("America/New_York")


class DataError(ValueError):
    """The input cannot be used. Nothing is filled or repaired silently."""


@dataclass(frozen=True, slots=True)
class Panel:
    """Bars of several symbols on the same sessions. Every array has shape (sessions, symbols).

    Row ``t`` becomes known when session ``t`` closes. ``ts`` is only the label of the session
    (midnight in New York, in UTC); using it as the time of knowledge would be look-ahead.
    """

    ts: tuple[datetime, ...]
    symbols: tuple[str, ...]
    open: Floats
    high: Floats
    low: Floats
    close: Floats
    volume: Floats

    def __post_init__(self) -> None:
        shape = (len(self.ts), len(self.symbols))
        for name in FIELDS:
            values = getattr(self, name)
            if values.shape != shape:
                raise DataError(f"{name} has shape {values.shape}, expected {shape}")
            if not (np.isfinite(values).all() and (values > 0).all()):
                raise DataError(f"{name} contains missing, zero or negative values")
        if any(b <= a for a, b in zip(self.ts, self.ts[1:], strict=False)):
            raise DataError("sessions must be unique and in time order")

    def __len__(self) -> int:
        return len(self.ts)

    @property
    def sessions(self) -> list[date]:
        return [ts.astimezone(EXCHANGE).date() for ts in self.ts]

    def index(self, day: date) -> int:
        """Position of the first session on or after ``day``; ``len(self)`` if there is none."""
        return sum(session < day for session in self.sessions)

    def part(self, start: int, stop: int) -> Panel:
        fields = {name: getattr(self, name)[start:stop] for name in FIELDS}
        return replace(self, ts=self.ts[start:stop], **fields)

    def before(self, day: date) -> Panel:
        """Only sessions before ``day``. What is cut off cannot be used by accident."""
        return self.part(0, self.index(day))

    def fingerprint(self) -> str:
        digest = hashlib.sha256()
        digest.update("|".join((*self.symbols, *(t.isoformat() for t in self.ts))).encode())
        for name in FIELDS:
            digest.update(np.ascontiguousarray(getattr(self, name), dtype="<f8").tobytes())
        return digest.hexdigest()


def load_panel(path: Path, symbols: Sequence[str]) -> Panel:
    """Read a Bars contract file. Every symbol must have a bar in every session."""
    if path.suffix == ".parquet":
        table = pa_parquet.read_table(path)
    elif path.suffix == ".csv":
        table = pa_csv.read_csv(
            path,
            convert_options=pa_csv.ConvertOptions(
                column_types={"symbol": pa.string(), "ts": pa.timestamp("us", tz="UTC")}
            ),
        )
    else:
        raise DataError(f"expected .parquet or .csv, got {path.name}")
    missing = {"ts", "symbol", *FIELDS} - set(table.column_names)
    if missing:
        raise DataError(f"missing columns: {sorted(missing)}")

    names = table.column("symbol").to_pylist()
    stamps = table.column("ts").to_pylist()
    if any(ts is None or ts.tzinfo is None for ts in stamps):
        raise DataError("ts must be timezone-aware and without nulls")
    wanted = set(symbols)
    calendar = sorted({ts for ts, name in zip(stamps, names, strict=True) if name in wanted})
    row = {ts: i for i, ts in enumerate(calendar)}
    column = {name: i for i, name in enumerate(symbols)}
    keep = [i for i, name in enumerate(names) if name in wanted]
    rows = np.array([row[stamps[i]] for i in keep], dtype=np.intp)
    columns = np.array([column[names[i]] for i in keep], dtype=np.intp)

    seen = np.zeros((len(calendar), len(symbols)), dtype=np.int64)
    np.add.at(seen, (rows, columns), 1)
    if (seen > 1).any():
        raise DataError("two bars for one symbol and session")
    if (seen == 0).any():
        gaps = {name: int((seen[:, i] == 0).sum()) for name, i in column.items()}
        raise DataError(f"sessions without a bar: { {k: v for k, v in gaps.items() if v} }")
    arrays = {}
    for name in FIELDS:
        values = np.full(seen.shape, np.nan)
        values[rows, columns] = np.asarray(table.column(name), dtype=np.float64)[keep]
        arrays[name] = values
    return Panel(tuple(ts.astimezone(UTC) for ts in calendar), tuple(symbols), **arrays)


def synthetic_panel(
    *, sessions: int, symbols: int, signal: float, seed: int, start: date = date(2015, 1, 1)
) -> Panel:
    """A random walk whose next move can depend on today's volume.

    A hidden AR(1) state ``x[t]`` is visible, with noise, in the log volume of session ``t``. The
    return from open ``t+1`` to open ``t+2`` is ``vol * (signal * x[t] + noise)``. With
    ``signal=0`` volume still moves, but says nothing about prices.
    """
    rng = np.random.default_rng(seed)
    shape = (sessions, symbols)
    daily_vol = 0.01
    shocks = rng.normal(size=shape)
    state = np.zeros(shape)
    for t in range(1, sessions):
        state[t] = 0.9 * state[t - 1] + np.sqrt(1 - 0.9**2) * shocks[t]
    volume = np.round(1e6 * np.exp(0.5 * state + 0.1 * rng.normal(size=shape)))

    edge = np.zeros(shape)
    edge[1:] = signal * state[:-1]
    # A common shock makes symbols correlated, as they are in real markets.
    noise = np.sqrt(0.3) * rng.normal(size=(sessions, 1)) + np.sqrt(0.7) * rng.normal(size=shape)
    intraday = daily_vol * (0.01 + edge + 0.9 * noise)
    gap = daily_vol * 0.4 * rng.normal(size=shape)
    gap[0] = 0.0
    log_close = np.cumsum(gap + intraday, axis=0)
    log_open = log_close - intraday
    wick = daily_vol * 0.3
    high = np.maximum(log_open, log_close) + wick * np.abs(rng.normal(size=shape))
    low = np.minimum(log_open, log_close) - wick * np.abs(rng.normal(size=shape))

    days: list[datetime] = []
    day = start
    while len(days) < sessions:
        if day.weekday() < 5:
            days.append(datetime.combine(day, time(), EXCHANGE).astimezone(UTC))
        day += timedelta(days=1)
    return Panel(
        ts=tuple(days),
        symbols=tuple(f"SYN{i}" for i in range(symbols)),
        open=100 * np.exp(log_open),
        high=100 * np.exp(high),
        low=100 * np.exp(low),
        close=100 * np.exp(log_close),
        volume=volume,
    )
