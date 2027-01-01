"""Turn probabilities into positions and run them through honest-backtester with costs."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from datetime import datetime
from decimal import ROUND_DOWN, Decimal

import numpy as np
from honest_bt import BacktestConfig, Bar, Bars, CostModel, run_backtest
from numpy.typing import NDArray

from mlwf.data import Floats, Panel

_LOT = Decimal("0.0001")  # fractional shares


class LongFlat:
    """Invest all equity while the last decision says long, otherwise hold cash.

    ``decisions`` maps the session label of a closed bar to long (True) or flat (False). Sessions
    without an entry keep the previous decision. A position is sized once, at entry, from the
    close of the decision session; it is not rebalanced while it is held.

    honest-backtester shows a strategy prices only, so the strategy keeps its own cash balance
    from the same cost model. A test checks it against the engine's ledger.
    """

    def __init__(self, decisions: Mapping[datetime, bool], capital: Decimal, costs: CostModel):
        self._decisions = decisions
        self._costs = costs
        self._long = False
        self._units = Decimal(0)
        self._target = Decimal(0)
        self.cash = capital

    def _settle(self, mid: Decimal) -> None:
        """Book the order of the previous close, which the engine fills at this open."""
        quantity = self._target - self._units
        if not quantity:
            return
        side = 1 if quantity > 0 else -1
        price = mid + side * (self._costs.half_spread(mid) + self._costs.slippage_at(mid))
        self.cash -= quantity * price
        self.cash -= self._costs.commission(abs(quantity), price, Decimal(1))
        self._units = self._target

    def on_bar(self, history: Bars) -> Decimal:
        bar = history[-1]
        self._settle(bar.open)
        self._long = self._decisions.get(bar.ts, self._long)
        if not self._long:
            self._target = Decimal(0)
        elif not self._units:
            self._target = (self.cash / bar.close).quantize(_LOT, rounding=ROUND_DOWN)
        return self._target


@dataclass(frozen=True, slots=True)
class Account:
    """Sum of one equal account per symbol."""

    returns: Floats  # daily, net of costs
    trades: int
    traded: float  # traded notional / starting capital
    costs: float  # spread + slippage + commission, as a fraction of starting capital
    exposure: float  # share of symbol-sessions closed with a position


def to_bars(panel: Panel, column: int) -> Bars:
    """Exact decimal copies of the float prices (shortest representation)."""

    def decimal(value: float) -> Decimal:
        return Decimal(repr(float(value)))

    return Bars(
        Bar(
            ts,
            panel.symbols[column],
            decimal(panel.open[t, column]),
            decimal(panel.high[t, column]),
            decimal(panel.low[t, column]),
            decimal(panel.close[t, column]),
            decimal(panel.volume[t, column]),
        )
        for t, ts in enumerate(panel.ts)
    )


def decisions(probability: Floats, horizon: int) -> dict[int, NDArray[np.bool_]]:
    """Long where p > 0.5, decided every ``horizon`` sessions: holding periods match labels."""
    return {t: probability[t] > 0.5 for t in range(0, len(probability), horizon)}


def run_account(
    panel: Panel,
    bars: list[Bars],
    probability: Floats,
    horizon: int,
    capital: int,
    costs: CostModel,
) -> Account:
    """Trade ``probability`` (one row per session of ``panel``) in every symbol."""
    chosen = decisions(probability, horizon)
    start = Decimal(capital)
    config = BacktestConfig(initial_cash=start, costs=costs, flatten_at_end=True)
    equity = np.zeros(len(panel))
    trades, traded, paid, held = 0, Decimal(0), Decimal(0), 0
    for column, series in enumerate(bars):
        plan = {panel.ts[t]: bool(row[column]) for t, row in chosen.items()}
        result = run_backtest(series, LongFlat(plan, start, costs), config)
        equity += np.array([float(point.equity) for point in result.equity])
        trades += len(result.trades)
        traded += sum((t.qty * t.price for t in result.trades), Decimal(0))
        paid += sum(
            (t.commission + t.spread_cost + t.slippage_cost for t in result.trades), Decimal(0)
        )
        held += sum(1 for point in result.equity if point.position)
    total = capital * len(bars)
    returns = equity / np.concatenate([[float(total)], equity[:-1]]) - 1
    return Account(
        returns=returns,
        trades=trades,
        traded=float(traded) / total,
        costs=float(paid) / total,
        exposure=held / equity.size / len(bars),
    )
