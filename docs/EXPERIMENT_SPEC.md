# Experiment spec: weekly direction of ten US ETFs

Written and committed on 2027-01-01, before any real bar was requested for this project. The commit
that adds this file is the proof of the order. The text below is not edited after results are known;
corrections go under "Amendments" with a date and a reason.

Up to this point the code has only seen synthetic data.

## Question

Do three simple models, given only past daily bars, forecast the direction of the next five sessions
better than the historical base rate, and is the improvement worth money after trading costs?

## Data

| | |
|---|---|
| Universe | SPY, QQQ, IWM, DIA, EFA, EEM, TLT, GLD, XLE, XLF |
| Source | Alpaca market data, SIP feed, daily bars, through market-data-pipeline v0.1.0 |
| Period | sessions 2016-01-01 to 2026-12-31 |
| Adjustment | `all`: splits, dividends and spin-offs |
| Missing data | the loader refuses the file if any symbol lacks a session; nothing is filled |

Limits of this universe:

- **Selection.** The ten funds were chosen in 2027 because they are large and liquid today. Funds that
  closed or faded are absent. This favours holding them, and therefore the naive baseline as much as the
  models, but the result says nothing about a universe that could have been chosen in 2016.
- **Dependence.** Seven of the ten are equity funds that move together. They are treated as one
  observation per session, not as ten.
- **Adjusted prices** are restated after later dividends. All features are unchanged by a rescaling of
  the past (tested), but adjusted prices are rounded to cents, which adds a little noise to old bars.

A daily bar counts as known when its session has closed. Its `ts` is only the session date.

## Target

`up = 1` if `open[t+6] > open[t+1]`, else 0, for a decision after the close of session `t`. The return
starts at the first price that can be traded after the decision and covers five sessions.

## Features

Eleven values per symbol and session, from bars up to `t`, defined in `src/mlwf/features.py`: returns
over 1, 5, 21 and 63 sessions, overnight gap and intraday return (all divided by 63-session volatility),
21-session volatility, 5/63-session volatility ratio, position in the 21-session range, distance from
the 50-session average, and volume against its 63-session history.

On training rows only: winsorise at 0.5 % and 99.5 %, standardise, keep the 8 features with the largest
absolute correlation with the target. Rows of all ten symbols are pooled; the symbol is not a feature.

## Models

| Model | Tuned on training data |
|---|---|
| `naive`: share of up labels in the training window | nothing |
| `logistic`: L2 logistic regression | penalty |
| `lightgbm`: boosted trees | leaves, leaf size, L2, rounds |
| `mlp`: PyTorch, one hidden layer, mean of 3 starts | width, weight decay, epochs |

Search spaces are in `src/mlwf/models.py`. Optuna random search, 20 trials per model and fold, seed
20270101.

## Splits

- Expanding training window from the start of the data (after 63 sessions of warm-up).
- Development: test years 2019, 2020, 2021, 2022, 2023.
- **Final test: 2024-01-01 to 2026-12-31**, folds 2024, 2025, 2026. Models are refitted at the start of
  each year by the same automatic procedure.
- Purge: a training label must be complete before the first test session. Embargo: 5 more sessions.
- Tuning uses the last 3 x 120 sessions of each training window as validation folds, with the same purge
  and embargo.

The final bars are downloaded after the development run has finished. The final test is opened once with
this configuration, whatever the development run shows.

The author and the tools used to write this code know in general how markets moved in 2024 to 2026. The
final test is unseen by the models, not by the world.

## Trading rule and costs

One account of 10,000 USD per symbol. Every 5 sessions: all equity long if `p > 0.5`, otherwise cash. No
short positions, no leverage, orders fill at the next open. Run through honest-backtester v0.1.0.

Costs per side: half of a 2 bps spread, 1 bps slippage, 0.5 bps commission, so 2.5 bps. Results are also
shown at 0, 2 and 5 times these costs. Cash earns no interest, which slightly penalises models that
leave the market.

## Judgement

Each model is compared with `naive` on the same sessions:

1. **Forecast:** naive log loss minus model log loss, averaged over symbols per session.
2. **Money:** daily net return of the model account minus that of the `naive` account, annualised.

Intervals come from a circular block bootstrap over sessions, blocks of 20, 10,000 resamples. The family
error rate is 5 % for three models (Bonferroni), so each interval has 98.3 % coverage.

- **Positive result:** in the final test, at least one model has both intervals entirely above zero.
- **Negative result:** anything else. It is then reported as negative in the README and REPORT, also if
  the development period, a single year, accuracy or the Sharpe ratio look good.

Brier score, AUC, accuracy, Sharpe, drawdown, exposure, turnover and cost sensitivity are reported for
information and decide nothing.

Three years are a short test. A negative result means that no advantage was demonstrated, not that none
exists.

## Counting

Every run is appended to `run_log.jsonl` when it starts and when it ends. One complete pass fits
3 models x 20 trials x 5 development folds = 300 tuned variants, and 180 in the final test. Any further
run is logged and mentioned in the report.

## Amendments

**2027-01-01, after the run. End of the data.** The run took place in the evening of 2026-12-31 New York
time. The data pipeline did not yet deliver the bar of that day, so the final test ended with the session
of 2026-12-30, one session earlier than planned. The run was not repeated. `scripts/run_real.sh` now ends
the download at the same place, so that it requests the data that were used. Nothing else was changed.

**2027-01-01, after the run. Counting error.** The text says that seven of the ten funds are equity funds.
It is eight: all except TLT and GLD. This has no effect on the method.
