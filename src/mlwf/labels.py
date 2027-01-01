"""The target: direction of the return that a decision at the close of session t can earn."""

from __future__ import annotations

import numpy as np

from mlwf.data import Floats, Panel


def forward_returns(panel: Panel, horizon: int) -> Floats:
    """``log(open[t+1+horizon] / open[t+1])``; NaN where the future is not in the panel.

    The first price anyone can trade after the close of session t is the open of t+1. Starting
    the target at ``close[t]`` would credit the model with an overnight gap it cannot capture.
    """
    if horizon < 1:
        raise ValueError("horizon must be at least 1")
    log_open = np.log(panel.open)
    out = np.full_like(log_open, np.nan)
    if len(panel) > horizon + 1:
        out[: -(horizon + 1)] = log_open[horizon + 1 :] - log_open[1:-horizon]
    return out


def direction(returns: Floats) -> Floats:
    """1.0 for a positive return, 0.0 otherwise, NaN where the return is unknown."""
    return np.where(np.isnan(returns), np.nan, (returns > 0).astype(np.float64))


def label_end(session: int, horizon: int) -> int:
    """Index of the session whose open completes the label of ``session``."""
    return session + 1 + horizon
