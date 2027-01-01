from __future__ import annotations

import numpy as np
import pytest
from hypothesis import given
from hypothesis import strategies as st

from mlwf.data import Panel
from mlwf.features import Preprocessor
from mlwf.labels import direction, forward_returns, label_end
from mlwf.splits import inner_folds, make_fold, walk_forward


@given(
    first=st.integers(0, 50),
    gap=st.integers(1, 300),
    horizon=st.integers(1, 20),
    embargo=st.integers(0, 20),
)
def test_purge_and_embargo(first: int, gap: int, horizon: int, embargo: int) -> None:
    start = first + gap
    fold = make_fold(first, range(start, start + 10), horizon=horizon, embargo=embargo)
    for t in fold.train:
        assert label_end(t, horizon) + embargo < start
    # ... and nothing is thrown away without need.
    assert label_end(fold.train.stop, horizon) + embargo >= start


def test_folds_are_ordered_and_cover_the_period() -> None:
    folds = walk_forward([100, 150, 220], first=10, horizon=5, embargo=3, min_train=50)
    assert [f.test for f in folds] == [range(100, 150), range(150, 220)]
    assert [f.train for f in folds] == [range(10, 91), range(10, 141)]


def test_inner_folds_stay_inside_the_training_window() -> None:
    train = range(10, 400)
    folds = inner_folds(train, count=3, size=60, horizon=5, embargo=5)
    assert folds[-1].test.stop == train.stop
    for fold in folds:
        assert fold.train.start == train.start
        assert fold.train.stop < fold.test.start
        assert set(fold.test) <= set(train)


def test_too_little_history_is_refused() -> None:
    with pytest.raises(ValueError, match="training sessions"):
        walk_forward([40, 60], first=10, horizon=5, embargo=3, min_train=50)
    with pytest.raises(ValueError, match="empty test range"):
        walk_forward([60, 60], first=10, horizon=5, embargo=3, min_train=10)


def test_label_is_the_return_from_the_next_open(panel: Panel) -> None:
    returns = forward_returns(panel, 5)
    assert returns[10, 1] == pytest.approx(np.log(panel.open[16, 1] / panel.open[11, 1]))
    assert np.isnan(returns[-6:]).all()
    assert not np.isnan(returns[:-6]).any()
    labels = direction(returns)
    assert labels[10, 1] == float(panel.open[16, 1] > panel.open[11, 1])
    assert np.isnan(labels[-6:]).all()


def test_preprocessor_scales_and_selects_with_training_rows() -> None:
    rng = np.random.default_rng(0)
    x = rng.normal(5, 3, size=(2000, 4))
    y = (x[:, 2] + rng.normal(size=2000) > 5).astype(float)
    prep = Preprocessor.fit(x, y, 1)
    assert prep.selected == (2,)
    z = prep.transform(x)
    assert z.mean() == pytest.approx(0, abs=1e-9)
    assert z.std() == pytest.approx(1)
    extreme = prep.transform(np.full((1, 4), 1e9))
    assert extreme[0, 0] < 5  # winsorised at the training quantile
