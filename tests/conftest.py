from __future__ import annotations

from dataclasses import replace
from datetime import date
from pathlib import Path

import pytest

from mlwf.config import Config, load_config
from mlwf.data import Panel, synthetic_panel

ROOT = Path(__file__).parents[1]


@pytest.fixture(scope="session")
def panel() -> Panel:
    return synthetic_panel(sessions=700, symbols=3, signal=0.3, seed=1)


@pytest.fixture(scope="session")
def small() -> Config:
    """All models on a short sample: two folds, two trials."""
    return replace(
        load_config(ROOT / "configs" / "synthetic_positive.toml"),
        dev=(date(2016, 9, 1), date(2017, 2, 1), date(2017, 7, 1)),
        min_train=200,
        trials=2,
        inner_folds=1,
        inner_size=60,
        resamples=500,
    )
