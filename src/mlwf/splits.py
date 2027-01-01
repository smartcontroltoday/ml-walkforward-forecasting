"""Time-ordered splits with purge and embargo. Indices are sessions, shared by all symbols."""

from __future__ import annotations

from collections.abc import Sequence
from dataclasses import dataclass
from itertools import pairwise

from mlwf.labels import label_end


@dataclass(frozen=True, slots=True)
class Fold:
    """Train on decisions ``train``, predict decisions ``test``. Both are half-open ranges."""

    train: range
    test: range


def make_fold(first: int, test: range, *, horizon: int, embargo: int) -> Fold:
    """The largest training range starting at ``first`` that may be used before ``test``.

    Purge: the label of the last training session must be complete before the first test session.
    Embargo: a further gap of ``embargo`` sessions, because neighbouring rows share most of their
    feature windows and are not independent of the test rows.
    """
    stop = first
    while label_end(stop, horizon) + embargo < test.start:
        stop += 1
    return Fold(range(first, stop), test)


def walk_forward(
    boundaries: Sequence[int], *, first: int, horizon: int, embargo: int, min_train: int
) -> list[Fold]:
    """One fold per pair of neighbouring boundaries, each with an expanding training range."""
    folds = []
    for start, stop in pairwise(boundaries):
        if stop <= start:
            raise ValueError(f"empty test range {start}..{stop}")
        fold = make_fold(first, range(start, stop), horizon=horizon, embargo=embargo)
        if len(fold.train) < min_train:
            raise ValueError(
                f"fold at session {start} has {len(fold.train)} training sessions, "
                f"{min_train} are required"
            )
        folds.append(fold)
    return folds


def inner_folds(train: range, *, count: int, size: int, horizon: int, embargo: int) -> list[Fold]:
    """Validation folds for tuning: the last ``count * size`` sessions of ``train``."""
    start = train.stop - count * size
    boundaries = [start + i * size for i in range(count + 1)]
    return walk_forward(
        boundaries, first=train.start, horizon=horizon, embargo=embargo, min_train=size
    )
