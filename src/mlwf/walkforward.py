"""Fit every model on every fold and collect out-of-sample probabilities."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from datetime import date

import numpy as np
import optuna

from mlwf.config import Config
from mlwf.data import Floats, Panel
from mlwf.features import LONG, Preprocessor, compute_features
from mlwf.labels import direction, forward_returns
from mlwf.models import MODELS, Model, Params, Task
from mlwf.splits import Fold, inner_folds, walk_forward

optuna.logging.set_verbosity(optuna.logging.WARNING)


@dataclass(frozen=True, slots=True)
class FoldRecord:
    """What was fitted where; goes into the results file."""

    model: str
    train_first: date
    train_last: date
    test_first: date
    test_last: date
    train_rows: int
    variants: int
    params: dict[str, float | int]


@dataclass(frozen=True, slots=True)
class Predictions:
    """Probabilities of shape (test sessions, symbols) per model, for sessions ``start..stop``."""

    start: int
    stop: int
    probability: dict[str, Floats]
    label: Floats  # NaN where the label needs prices after the end of the panel
    tests: list[range]  # the test range of each fold, in sessions of the panel
    folds: list[FoldRecord]

    @property
    def variants(self) -> int:
        return sum(fold.variants for fold in self.folds)


@dataclass(frozen=True, slots=True)
class _Data:
    x: Floats  # (sessions, symbols, features)
    y: Floats  # (sessions, symbols)

    def rows(self, sessions: range) -> tuple[Floats, Floats]:
        part = slice(sessions.start, sessions.stop)
        x, y = self.x[part], self.y[part]
        return x.reshape(-1, x.shape[2]), y.reshape(-1)


def _fit_predict(
    data: _Data, fold: Fold, model: Model, params: Params, config: Config
) -> tuple[Floats, Floats]:
    """Fit on the fold's training rows, preprocessing included. Returns test p and test y."""
    x, y = data.rows(fold.train)
    x_test, y_test = data.rows(fold.test)
    prep = Preprocessor.fit(x, y, config.select_k)
    task = Task(prep.transform(x), y, prep.transform(x_test), config.seed, config.threads)
    return model.predict(task, params), y_test


def log_loss(y: Floats, p: Floats) -> Floats:
    """Per-row log loss. Probabilities are clipped, so one extreme value cannot be infinite."""
    p = np.clip(p, 1e-6, 1 - 1e-6)
    loss: Floats = -(y * np.log(p) + (1 - y) * np.log(1 - p))
    return loss


def _tune(data: _Data, train: range, model: Model, config: Config) -> Params:
    """Choose parameters by validation folds inside ``train``. Nothing else is visible here.

    The sampler is random search: its proposals do not depend on earlier scores, so a rounding
    difference between platforms cannot send the search down another path.
    """
    folds = inner_folds(
        train,
        count=config.inner_folds,
        size=config.inner_size,
        horizon=config.horizon,
        embargo=config.embargo,
    )

    def objective(trial: optuna.Trial) -> float:
        params = model.space(trial)
        losses = []
        for fold in folds:
            p, y = _fit_predict(data, fold, model, params, config)
            losses.append(float(log_loss(y, p).mean()))
        return round(float(np.mean(losses)), 8)

    study = optuna.create_study(sampler=optuna.samplers.RandomSampler(seed=config.seed))
    study.optimize(objective, n_trials=config.trials)
    return model.space(optuna.trial.FixedTrial(study.best_params))  # type: ignore[arg-type]


def predict(panel: Panel, boundaries: Sequence[date], config: Config) -> Predictions:
    """Walk forward over ``boundaries``. Sessions from the last boundary on are cut off first."""
    panel = panel.before(boundaries[-1])
    if panel.sessions[0] > boundaries[0]:
        raise ValueError("no history before the first test session")
    data = _Data(compute_features(panel), direction(forward_returns(panel, config.horizon)))
    folds = walk_forward(
        [panel.index(day) for day in boundaries],
        first=LONG,
        horizon=config.horizon,
        embargo=config.embargo,
        min_train=config.min_train,
    )
    start, stop = folds[0].test.start, folds[-1].test.stop
    shape = (stop - start, len(panel.symbols))
    probability = {name: np.full(shape, np.nan) for name in config.models}
    records = []
    days = panel.sessions
    for fold in folds:
        for name in config.models:
            model = MODELS[name]
            params = _tune(data, fold.train, model, config) if model.tuned else {}
            p, _ = _fit_predict(data, fold, model, params, config)
            part = slice(fold.test.start - start, fold.test.stop - start)
            probability[name][part] = p.reshape(-1, len(panel.symbols))
            records.append(
                FoldRecord(
                    model=name,
                    train_first=days[fold.train.start],
                    train_last=days[fold.train.stop - 1],
                    test_first=days[fold.test.start],
                    test_last=days[fold.test.stop - 1],
                    train_rows=len(fold.train) * len(panel.symbols),
                    variants=config.trials if model.tuned else 1,
                    params=dict(params),
                )
            )
    return Predictions(
        start, stop, probability, data.y[start:stop], [fold.test for fold in folds], records
    )
