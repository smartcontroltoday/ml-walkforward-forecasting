from __future__ import annotations

from decimal import Decimal

import numpy as np
import pytest
from honest_bt import BacktestConfig, CostModel, audit_lookahead, run_backtest
from hypothesis import given, settings
from hypothesis import strategies as st

from mlwf.backtest import LongFlat, run_account, to_bars
from mlwf.data import synthetic_panel

PANEL = synthetic_panel(sessions=80, symbols=2, signal=0.0, seed=9)
BARS = [to_bars(PANEL, column) for column in range(2)]
COSTS = CostModel(spread_bps=Decimal(2), slippage_bps=Decimal(1), commission_bps=Decimal("0.5"))
CAPITAL = Decimal(10_000)


@settings(max_examples=40, deadline=None)
@given(st.lists(st.booleans(), min_size=80, max_size=80))
def test_cash_kept_by_the_strategy_equals_the_ledger(wanted: list[bool]) -> None:
    strategy = LongFlat(dict(zip(PANEL.ts, wanted, strict=True)), CAPITAL, COSTS)
    result = run_backtest(BARS[0], strategy, BacktestConfig(initial_cash=CAPITAL, costs=COSTS))
    assert abs(strategy.cash - result.equity[-1].cash) < Decimal("1e-15")


def test_decision_is_filled_at_the_next_open() -> None:
    plan = {ts: i == 10 for i, ts in enumerate(PANEL.ts)}
    result = run_backtest(
        BARS[0], LongFlat(plan, CAPITAL, CostModel()), BacktestConfig(initial_cash=CAPITAL)
    )
    buy, sell = result.trades
    assert (buy.ts, sell.ts) == (PANEL.ts[11], PANEL.ts[12])
    assert buy.price == BARS[0][11].open
    assert buy.qty * BARS[0][10].close <= CAPITAL


def test_strategy_passes_the_lookahead_audit() -> None:
    plan = {ts: i % 3 == 0 for i, ts in enumerate(PANEL.ts)}
    report = audit_lookahead(BARS[0], lambda: LongFlat(plan, CAPITAL, COSTS))
    assert report.passed


def test_always_long_is_buy_and_hold() -> None:
    account = run_account(PANEL, BARS, np.ones((80, 2)), 5, 10_000, CostModel())
    assert account.trades == 4  # one purchase and one final sale per symbol
    expected = (PANEL.close[-1] / PANEL.open[1] - 1).mean()
    # Shares are sized at the first close and bought at the next open, hence not exactly equal.
    assert np.prod(1 + account.returns) - 1 == pytest.approx(expected, abs=0.01)


def test_flat_earns_and_pays_nothing() -> None:
    account = run_account(PANEL, BARS, np.zeros((80, 2)), 5, 10_000, COSTS)
    assert account.trades == 0
    assert (account.returns == 0).all()


def test_decisions_are_made_once_per_horizon() -> None:
    """Probabilities that change every day may move the position every fifth day only."""
    probability = np.tile((np.arange(80) % 2)[:, None], 2).astype(float)
    account = run_account(PANEL, BARS, probability, 5, 10_000, COSTS)
    assert account.trades == 2 * 16  # decisions at 0, 5, .., 75 alternate; first is flat


def test_costs_reduce_the_result() -> None:
    probability = np.random.default_rng(0).uniform(size=(80, 2))
    free = run_account(PANEL, BARS, probability, 5, 10_000, CostModel())
    paid = run_account(PANEL, BARS, probability, 5, 10_000, COSTS)
    assert paid.costs > 0
    assert np.prod(1 + paid.returns) < np.prod(1 + free.returns)
    # 2.5 bps per side: half of the spread, slippage, commission.
    assert paid.costs / paid.traded == pytest.approx(2.5e-4, rel=1e-3)
