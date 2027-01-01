"""Comparison with the naive baseline: forecast quality, net returns, uncertainty, verdict."""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from mlwf.backtest import Account, run_account, to_bars
from mlwf.config import Config
from mlwf.data import Floats, Panel
from mlwf.models import NAIVE
from mlwf.walkforward import Predictions, log_loss

YEAR = 252

BEATS = "beats naive"
FORECAST_ONLY = "forecast only"
NO_EVIDENCE = "no evidence"
WORSE = "worse than naive"


@dataclass(frozen=True, slots=True)
class Interval:
    estimate: float
    low: float
    high: float


@dataclass(frozen=True, slots=True)
class Row:
    """One line of the results table."""

    model: str
    log_loss: float
    brier: float
    auc: float
    accuracy: float
    log_loss_gain: Interval | None  # naive minus model; positive is better
    net_return: float  # annualised, geometric
    volatility: float
    sharpe: float | None
    max_drawdown: float
    exposure: float
    trades: int
    turnover: float  # traded notional per year / starting capital
    cost_per_year: float  # fraction of starting capital
    return_gain: Interval | None  # annualised mean daily net return, model minus naive
    verdict: str


@dataclass(frozen=True, slots=True)
class Evaluation:
    sessions: int
    up_share: float
    rows: list[Row]
    buy_and_hold_return: float
    cost_sensitivity: dict[str, list[float]]  # annualised net return per cost multiplier

    @property
    def positive(self) -> bool:
        return any(row.verdict == BEATS for row in self.rows)


def auc(y: Floats, p: Floats) -> float:
    """Probability that a random up row is ranked above a random down row; ties count half."""
    _, inverse, counts = np.unique(p, return_inverse=True, return_counts=True)
    ranks = (np.cumsum(counts) - (counts - 1) / 2)[inverse]
    ups = float(y.sum())
    downs = len(y) - ups
    if not ups or not downs:
        return float("nan")
    return float((ranks[y == 1].sum() - ups * (ups + 1) / 2) / (ups * downs))


def auc_by_fold(y: Floats, p: Floats, folds: list[slice]) -> float:
    """Mean AUC over folds, weighted by sessions. Folds are never pooled: their models differ.

    Pooling would give the constant baseline an AUC other than 0.5, because its constant moves
    from fold to fold.
    """
    values = [auc(y[part].ravel(), p[part].ravel()) for part in folds]
    return float(np.average(values, weights=[part.stop - part.start for part in folds]))


def block_bootstrap(
    series: Floats, *, block: int, resamples: int, alpha: float, seed: int
) -> Interval:
    """Percentile interval for the mean of a dependent series (circular moving blocks).

    Neighbouring days share label windows and holding periods, so resampling single days would
    give intervals that are too narrow.
    """
    n = len(series)
    if n < 2 * block:
        raise ValueError(f"{n} observations are too few for blocks of {block}")
    rng = np.random.default_rng(seed)
    full, rest = divmod(n, block)
    wrapped = np.concatenate([[0.0], np.cumsum(np.concatenate([series, series]))])
    starts = rng.integers(0, n, size=(resamples, full + 1))
    lengths = np.append(np.full(full, block), rest)
    means = (wrapped[starts + lengths] - wrapped[starts]).sum(axis=1) / n
    low, high = np.quantile(means, [alpha / 2, 1 - alpha / 2])
    return Interval(float(series.mean()), float(low), float(high))


def verdict(log_loss_gain: Interval, return_gain: Interval) -> str:
    """The decision rule. Both intervals have to lie above zero for a positive result."""
    if log_loss_gain.low > 0:
        return BEATS if return_gain.low > 0 else FORECAST_ONLY
    return WORSE if log_loss_gain.high < 0 else NO_EVIDENCE


def _annual(returns: Floats) -> float:
    return float(np.prod(1 + returns) ** (YEAR / len(returns)) - 1)


def _drawdown(returns: Floats) -> float:
    equity = np.concatenate([[1.0], np.cumprod(1 + returns)])
    return float((1 - equity / np.maximum.accumulate(equity)).max())


def evaluate(panel: Panel, predictions: Predictions, config: Config) -> Evaluation:
    """Score all models on the same sessions. ``panel`` must be the one given to ``predict``."""
    test = panel.part(predictions.start, predictions.stop)
    bars = [to_bars(test, column) for column in range(len(test.symbols))]
    known = ~np.isnan(predictions.label).any(axis=1)
    y = predictions.label[known]
    # Labels are missing only at the very end, so the known sessions are a prefix.
    last = int(known.sum())
    folds = [
        slice(r.start - predictions.start, min(r.stop - predictions.start, last))
        for r in predictions.tests
    ]
    alpha = config.alpha / (len(config.models) - 1)  # Bonferroni: one test per non-naive model

    def account(probability: Floats, multiplier: float = 1.0) -> Account:
        return run_account(
            test, bars, probability, config.horizon, config.capital, config.costs(multiplier)
        )

    def interval(series: Floats) -> Interval:
        return block_bootstrap(
            series, block=config.block, resamples=config.resamples, alpha=alpha, seed=config.seed
        )

    naive_loss = log_loss(y, predictions.probability[NAIVE][known]).mean(axis=1)
    naive_account = account(predictions.probability[NAIVE])
    rows = []
    for name in config.models:
        probability = predictions.probability[name]
        p = probability[known]
        result = naive_account if name == NAIVE else account(probability)
        loss_gain = return_gain = None
        outcome = "baseline"
        # Symbols move together, so one session is one observation: average over symbols first.
        loss = log_loss(y, p).mean(axis=1)
        if name != NAIVE:
            loss_gain = interval(naive_loss - loss)
            daily = interval(result.returns - naive_account.returns)
            return_gain = Interval(daily.estimate * YEAR, daily.low * YEAR, daily.high * YEAR)
            outcome = verdict(loss_gain, return_gain)
        deviation = float(result.returns.std(ddof=1))
        years = len(test) / YEAR
        rows.append(
            Row(
                model=name,
                log_loss=float(loss.mean()),
                brier=float(((p - y) ** 2).mean()),
                auc=auc_by_fold(y, p, folds),
                accuracy=float(((p > 0.5) == (y == 1)).mean()),
                log_loss_gain=loss_gain,
                net_return=_annual(result.returns),
                volatility=deviation * YEAR**0.5,
                sharpe=float(result.returns.mean()) / deviation * YEAR**0.5 if deviation else None,
                max_drawdown=_drawdown(result.returns),
                exposure=result.exposure,
                trades=result.trades,
                turnover=result.traded / years,
                cost_per_year=result.costs / years,
                return_gain=return_gain,
                verdict=outcome,
            )
        )
    return Evaluation(
        sessions=int(known.sum()),
        up_share=float(y.mean()),
        rows=rows,
        buy_and_hold_return=_annual(account(np.ones_like(predictions.label)).returns),
        cost_sensitivity={
            name: [
                _annual(account(predictions.probability[name], m).returns)
                for m in config.cost_multipliers
            ]
            for name in config.models
        },
    )
