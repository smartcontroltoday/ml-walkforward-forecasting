from __future__ import annotations

from dataclasses import replace

import numpy as np
import pytest

from mlwf.config import Config
from mlwf.data import Panel
from mlwf.evaluate import (
    BEATS,
    FORECAST_ONLY,
    NO_EVIDENCE,
    WORSE,
    Interval,
    auc,
    block_bootstrap,
    evaluate,
    verdict,
)
from mlwf.report import conclusion, to_markdown
from mlwf.walkforward import predict


def test_auc_by_hand() -> None:
    y = np.array([0.0, 0.0, 1.0, 1.0])
    assert auc(y, np.array([0.1, 0.4, 0.35, 0.8])) == 0.75
    assert auc(y, np.array([0.5, 0.5, 0.5, 0.5])) == 0.5


def test_bootstrap_interval_covers_the_mean_of_dependent_data() -> None:
    """Moving averages of noise, like overlapping labels. Single-day resampling must fail here."""
    rng = np.random.default_rng(0)
    hits = {1: 0, 20: 0}
    runs = 300
    for run in range(runs):
        noise = rng.normal(size=504)
        series = np.convolve(noise, np.ones(5) / 5, mode="valid")
        for block in hits:
            ci = block_bootstrap(series, block=block, resamples=400, alpha=0.05, seed=run)
            hits[block] += ci.low <= 0 <= ci.high
    assert hits[20] / runs > 0.88
    assert hits[1] / runs < 0.75


def test_bootstrap_of_a_constant_is_that_constant() -> None:
    ci = block_bootstrap(np.full(100, 0.5), block=7, resamples=50, alpha=0.05, seed=0)
    assert ci.low == pytest.approx(0.5)
    assert ci.high == pytest.approx(0.5)


def test_verdict_needs_both_intervals() -> None:
    up, unclear, down = Interval(1, 0.5, 2), Interval(0.1, -1, 1), Interval(-1, -2, -0.5)
    assert verdict(up, up) == BEATS
    assert verdict(up, unclear) == FORECAST_ONLY
    assert verdict(unclear, up) == NO_EVIDENCE
    assert verdict(down, up) == WORSE


def test_every_model_is_compared_with_naive_and_reported(panel: Panel, small: Config) -> None:
    predictions = predict(panel, small.dev, small)
    result = evaluate(panel.before(small.dev[-1]), predictions, small)
    assert [row.model for row in result.rows] == list(small.models)
    assert result.rows[0].auc == 0.5
    for row in result.rows[1:]:
        assert row.log_loss_gain is not None
        assert row.return_gain is not None
        assert row.log_loss_gain.estimate == pytest.approx(result.rows[0].log_loss - row.log_loss)
    text = to_markdown(small, "dev", predictions, result)
    assert all(f"| {name} |" in text for name in small.models)
    assert conclusion(result) in text


def test_noise_is_reported_as_a_negative_result(panel: Panel, small: Config) -> None:
    config = replace(small, models=("naive", "logistic"))
    predictions = predict(panel, config.dev, config)
    rng = np.random.default_rng(0)
    predictions.probability["logistic"][:] = rng.uniform(0.3, 0.7, predictions.label.shape)
    result = evaluate(panel.before(config.dev[-1]), predictions, config)
    assert not result.positive
    assert conclusion(result).startswith("Negative result")
