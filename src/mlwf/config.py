"""Experiment configuration, read from TOML. Unknown or missing keys are errors."""

from __future__ import annotations

import hashlib
import json
import tomllib
from dataclasses import asdict, dataclass, fields
from datetime import date
from decimal import Decimal
from pathlib import Path
from typing import Any

from honest_bt import CostModel

from mlwf.models import MODELS, NAIVE


@dataclass(frozen=True, slots=True)
class Synthetic:
    sessions: int
    symbols: int
    signal: float
    seed: int


@dataclass(frozen=True, slots=True)
class Config:
    name: str
    seed: int
    threads: int
    horizon: int  # sessions; also the number of sessions between two decisions
    select_k: int
    embargo: int
    min_train: int
    dev: tuple[date, ...]  # fold boundaries; the last one is exclusive
    final: tuple[date, ...]  # boundaries of the sealed final test, or empty
    trials: int
    inner_folds: int
    inner_size: int
    models: tuple[str, ...]
    spread_bps: float
    slippage_bps: float
    commission_bps: float
    cost_multipliers: tuple[float, ...]
    capital: int  # per symbol
    block: int
    resamples: int
    alpha: float
    symbols: tuple[str, ...] = ()
    synthetic: Synthetic | None = None

    def __post_init__(self) -> None:
        if self.models[:1] != (NAIVE,) or len(self.models) < 2:
            raise ValueError("models must start with 'naive' and name at least one more")
        unknown = set(self.models) - set(MODELS)
        if unknown:
            raise ValueError(f"unknown models: {sorted(unknown)}")
        if (self.synthetic is None) == (not self.symbols):
            raise ValueError("give either symbols or a [synthetic] table")
        if len(self.dev) < 2 or list(self.dev) != sorted(set(self.dev)):
            raise ValueError("dev needs at least two increasing dates")
        if self.final and (len(self.final) < 2 or list(self.final) != sorted(set(self.final))):
            raise ValueError("final needs at least two increasing dates")
        if self.final and self.final[0] < self.dev[-1]:
            raise ValueError("the final test must start after the development period")
        if self.block < self.horizon:
            raise ValueError("bootstrap blocks must be at least as long as the label horizon")

    @property
    def sha256(self) -> str:
        text = json.dumps(asdict(self), sort_keys=True, default=str)
        return hashlib.sha256(text.encode()).hexdigest()

    def costs(self, multiplier: float = 1.0) -> CostModel:
        def scaled(bps: float) -> Decimal:
            return Decimal(str(bps)) * Decimal(str(multiplier))

        return CostModel(
            spread_bps=scaled(self.spread_bps),
            slippage_bps=scaled(self.slippage_bps),
            commission_bps=scaled(self.commission_bps),
        )


def load_config(path: Path) -> Config:
    raw: dict[str, Any] = tomllib.loads(path.read_text(encoding="utf-8"))
    values: dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, dict) and key != "synthetic":
            values.update(value)  # tables only group the keys for the reader
        else:
            values[key] = value
    known = {field.name for field in fields(Config)}
    if set(values) - known:
        raise ValueError(f"unknown keys in {path.name}: {sorted(set(values) - known)}")
    for key, value in values.items():
        if isinstance(value, list):
            values[key] = tuple(value)
    if "synthetic" in values:
        values["synthetic"] = Synthetic(**values["synthetic"])
    values.setdefault("final", ())
    return Config(**values)
