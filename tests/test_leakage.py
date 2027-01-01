"""Changing the future must not change anything that was known before it."""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import replace

import numpy as np
import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlwf.config import Config
from mlwf.data import FIELDS, Floats, Panel, synthetic_panel
from mlwf.features import LONG, compute_features
from mlwf.labels import forward_returns, label_end
from mlwf.walkforward import predict

PANEL = synthetic_panel(sessions=160, symbols=2, signal=0.3, seed=5)


def change_from(panel: Panel, first: int, seed: int) -> Panel:
    """Replace every value from session ``first`` on by other positive numbers."""
    rng = np.random.default_rng(seed)
    fields = {}
    for name in FIELDS:
        values = getattr(panel, name).copy()
        values[first:] *= rng.uniform(0.2, 5.0, size=values[first:].shape)
        fields[name] = values
    return replace(panel, **fields)


def leaks(feature: Callable[[Panel], Floats], first: int, seed: int) -> bool:
    before = feature(PANEL)[:first]
    after = feature(change_from(PANEL, first, seed))[:first]
    return not np.array_equal(before, after, equal_nan=True)


@settings(max_examples=60, deadline=None)
@given(first=st.integers(1, len(PANEL) - 1), seed=st.integers(0, 2**32 - 1))
def test_future_data_do_not_change_past_features(first: int, seed: int) -> None:
    assert not leaks(compute_features, first, seed)


def test_the_check_catches_a_leaking_feature() -> None:
    """Scaling with full-sample statistics is the classic mistake; the check has to see it."""

    def scaled_on_everything(panel: Panel) -> Floats:
        return (panel.close - panel.close.mean(axis=0)) / panel.close.std(axis=0)

    def uses_tomorrow(panel: Panel) -> Floats:
        return np.vstack([panel.close[1:], panel.close[-1:]])

    assert leaks(scaled_on_everything, 100, 0)
    assert leaks(uses_tomorrow, 100, 0)


def test_features_do_use_the_latest_closed_bar() -> None:
    """The opposite mistake, a stale feature, would also pass the leakage test."""
    changed = compute_features(change_from(PANEL, 120, 0))[120]
    assert (changed != compute_features(PANEL)[120]).all()


def test_features_ignore_the_price_level() -> None:
    """A later split or dividend rescales adjusted history; features must not reveal it."""
    factor = np.array([0.1, 7.0])
    scaled = replace(
        PANEL, **{n: getattr(PANEL, n) * factor for n in ("open", "high", "low", "close")}
    )
    np.testing.assert_allclose(
        compute_features(scaled)[LONG:], compute_features(PANEL)[LONG:], atol=1e-9
    )


@settings(max_examples=40, deadline=None)
@given(first=st.integers(1, len(PANEL) - 1), horizon=st.integers(1, 10))
def test_labels_change_only_where_their_window_reaches_the_change(first: int, horizon: int) -> None:
    before = forward_returns(PANEL, horizon)
    after = forward_returns(change_from(PANEL, first, 1), horizon)
    for t in range(len(PANEL)):
        same = np.array_equal(before[t], after[t], equal_nan=True)
        if label_end(t, horizon) < first:
            assert same
        elif label_end(t, horizon) < len(PANEL) and t + 1 < first:
            assert not same


@pytest.mark.parametrize("name", ["naive", "logistic", "lightgbm", "mlp"])
def test_future_data_do_not_change_past_predictions(panel: Panel, small: Config, name: str) -> None:
    """End to end: tuning, selection, scaling and fitting included."""
    config = replace(small, models=("naive", name) if name != "naive" else ("naive", "logistic"))
    base = predict(panel, config.dev, config)
    first = panel.index(config.dev[1]) + 20  # inside the second test fold
    other = predict(change_from(panel, first, 2), config.dev, config)
    known = first - base.start
    np.testing.assert_array_equal(base.probability[name][:known], other.probability[name][:known])
    if name != "naive":
        assert (base.probability[name][known:] != other.probability[name][known:]).any()


def test_predictions_do_not_need_the_bars_after_the_period(panel: Panel, small: Config) -> None:
    cut = panel.before(small.dev[-1])
    config = replace(small, models=("naive", "logistic"))
    full, short = (predict(p, config.dev, config) for p in (panel, cut))
    np.testing.assert_array_equal(full.probability["logistic"], short.probability["logistic"])
    np.testing.assert_array_equal(full.label, short.label)
    assert np.isnan(full.label[-(config.horizon + 1) :]).all()
