"""Features of session t, computed from bars up to and including session t.

Every feature is unchanged if all prices of a symbol are multiplied by a constant. That matters
for adjusted data: a later split or dividend rescales the whole past, and a feature that used the
price level would leak it.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

from mlwf.data import Floats, Panel

LONG = 63

FEATURES = (
    "ret_1",
    "ret_5",
    "ret_21",
    "ret_63",
    "gap",
    "intraday",
    "log_vol_21",
    "vol_ratio_5_63",
    "range_pos_21",
    "ma_dist_50",
    "volume_z_63",
)


def _windows(values: Floats, n: int) -> Floats:
    """Trailing windows: result[t] holds values[t-n+1 .. t], NaN where the window is too short."""
    padded = np.vstack([np.full((n - 1, values.shape[1]), np.nan), values])
    windows: Floats = sliding_window_view(padded, n, axis=0)
    return windows


def _change(values: Floats, n: int) -> Floats:
    out = np.full_like(values, np.nan)
    out[n:] = values[n:] - values[:-n]
    return out


def compute_features(panel: Panel) -> Floats:
    """Array of shape (sessions, symbols, features). Rows without enough history are all NaN."""
    close, open_ = np.log(panel.close), np.log(panel.open)
    ret = _change(close, 1)
    vol = _windows(ret, LONG).std(axis=2, ddof=1)
    previous_close = close - ret
    high21 = np.log(_windows(panel.high, 21).max(axis=2))
    low21 = np.log(_windows(panel.low, 21).min(axis=2))
    volume = np.log(panel.volume)
    volume_window = _windows(volume, LONG)
    columns = {
        "ret_1": ret / vol,
        "ret_5": _change(close, 5) / (vol * np.sqrt(5)),
        "ret_21": _change(close, 21) / (vol * np.sqrt(21)),
        "ret_63": _change(close, 63) / (vol * np.sqrt(63)),
        "gap": (open_ - previous_close) / vol,
        "intraday": (close - open_) / vol,
        "log_vol_21": np.log(_windows(ret, 21).std(axis=2, ddof=1)),
        "vol_ratio_5_63": np.log(np.sqrt((_windows(ret, 5) ** 2).mean(axis=2)) / vol),
        "range_pos_21": (close - low21) / (high21 - low21),
        "ma_dist_50": (close - _windows(close, 50).mean(axis=2)) / (vol * np.sqrt(50)),
        "volume_z_63": (volume - volume_window.mean(axis=2)) / volume_window.std(axis=2, ddof=1),
    }
    features = np.stack([columns[name] for name in FEATURES], axis=2)
    features[:LONG] = np.nan
    if not np.isfinite(features[LONG:]).all():
        raise ValueError("a feature is not finite; the data contain a constant price or volume")
    return features


@dataclass(frozen=True, slots=True)
class Preprocessor:
    """Winsorising, scaling and feature selection. All numbers come from ``fit`` rows only."""

    low: Floats
    high: Floats
    mean: Floats
    std: Floats
    selected: tuple[int, ...]

    @classmethod
    def fit(cls, x: Floats, y: Floats, k: int) -> Preprocessor:
        low, high = np.quantile(x, [0.005, 0.995], axis=0)
        clipped = np.clip(x, low, high)
        mean, std = clipped.mean(axis=0), clipped.std(axis=0)
        std = np.where(std > 0, std, 1.0)
        z = (clipped - mean) / std
        score = np.abs(z.T @ (y - y.mean())) / len(y)
        # Stable sort, so equal scores are resolved by column order.
        best = np.argsort(-score, kind="stable")[:k]
        return cls(low, high, mean, std, tuple(sorted(int(i) for i in best)))

    def transform(self, x: Floats) -> Floats:
        z: Floats = (np.clip(x, self.low, self.high) - self.mean) / self.std
        return z[:, list(self.selected)]
