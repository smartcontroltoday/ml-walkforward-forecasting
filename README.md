# ml-walkforward-forecasting

A machine learning experiment pipeline for daily market bars that is built to avoid fooling yourself. It
asks one question: does a model beat a naive forecast on unseen data, by more than chance, after trading
costs?

On ten US ETFs the answer was **no**. Logistic regression, LightGBM and a small PyTorch network were
compared with the historical base rate on 2024 to 2026 data, under a
[spec committed before the data were requested](docs/EXPERIMENT_SPEC.md). None of them did better. The same
pipeline does find a signal that was planted in synthetic data, so "no" is an answer it gives for a reason.

## Quick start

Needs [uv](https://docs.astral.sh/uv/), which installs Python if necessary. Runs on macOS (Apple silicon)
and Linux (x86-64), on the CPU, without keys or market data. LightGBM needs `libgomp1` on Linux, which only
minimal container images lack.

```bash
git clone https://github.com/smartcontroltoday/ml-walkforward-forecasting.git
cd ml-walkforward-forecasting
uv run mlwf demo --check results/synthetic
```

After the installation this takes about 15 seconds. It runs two controls, writes their tables to
`out/demo/` and compares them with the committed results.

## Part A: synthetic controls, reproducible by anyone

Both data sets are random walks for six symbols. In the first, today's volume says something about the
next day's return. In the second it does not.

From the output of the command above:

| Planted signal | Log loss | Gain over naive, 98.3% CI | Net gain over naive, % p.a. | Verdict |
| --- | --- | --- | --- | --- |
| naive | 0.6901 | - | - | baseline |
| logistic | 0.6263 | +0.0637 [+0.0415, +0.0863] | +12.3 [+6.0, +19.6] | beats naive |
| lightgbm | 0.6361 | +0.0540 [+0.0347, +0.0742] | +11.5 [+5.1, +18.2] | beats naive |
| mlp | 0.6309 | +0.0592 [+0.0401, +0.0790] | +11.4 [+4.9, +18.8] | beats naive |

| No signal | Log loss | Gain over naive, 98.3% CI | Net gain over naive, % p.a. | Verdict |
| --- | --- | --- | --- | --- |
| naive | 0.6882 | - | - | baseline |
| logistic | 0.6884 | -0.0002 [-0.0005, +0.0001] | +0.0 [+0.0, +0.0] | no evidence |
| lightgbm | 0.6890 | -0.0008 [-0.0040, +0.0024] | +0.1 [-1.4, +2.0] | no evidence |
| mlp | 0.6910 | -0.0028 [-0.0060, +0.0004] | -1.3 [-3.3, +0.4] | no evidence |

These numbers describe invented data and say nothing about markets. CI fails if either control gives the
wrong answer.

One data set per control could be luck, so `uv run python scripts/calibrate.py --seeds 30 --out
results/calibration.md` repeats the experiment with 30 data sets per signal strength (takes several
minutes). Number of `beats naive` verdicts out of 30:

| Signal | logistic | lightgbm | mlp | any model |
| --- | --- | --- | --- | --- |
| 0 | 0 | 0 | 0 | 0 |
| 0.1 | 3 | 6 | 4 | 6 |
| 0.2 | 29 | 25 | 28 | 29 |
| 0.3 | 30 | 30 | 30 | 30 |

No false alarm in 30 runs, and weak signals are mostly missed: with this much data the test is strict.

## Part B: real data, needs your own Alpaca keys

Weekly direction of SPY, QQQ, IWM, DIA, EFA, EEM, TLT, GLD, XLE and XLF. Final test from 2024-01-02 to
2026-12-30, opened once. From [results/real/final.md](results/real/final.md):

| Model | Log loss | Gain over naive, 98.3% CI | Net return p.a. | Net gain over naive, % p.a. | Verdict |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6848 | - | 14.1% | - | baseline |
| logistic | 0.6847 | +0.0000 [-0.0008, +0.0008] | 14.1% | +0.0 [+0.0, +0.0] | no evidence |
| lightgbm | 0.6855 | -0.0008 [-0.0039, +0.0025] | 14.1% | +0.0 [+0.0, +0.0] | no evidence |
| mlp | 0.6862 | -0.0015 [-0.0052, +0.0023] | 14.1% | +0.0 [+0.0, +0.0] | no evidence |

**Negative result: no model beat the naive baseline after costs.** The 14.1% a year is the return of the
ten funds in that period. Every model stayed invested at every decision, so all of them earned exactly
that. [REPORT.md](REPORT.md) discusses this and the development years.

To repeat it, get [market-data-pipeline](vendor/README.md#data) v0.1.0, put your keys in its `.env`, then:

```bash
MDP_DIR=../market-data-pipeline scripts/run_real.sh
```

The repository contains the configuration, the aggregated results and the run log. Bars are not included,
because the licence of the data does not allow it.

## How it works

```mermaid
flowchart LR
    B[Bars file or<br/>synthetic panel] --> F[Features up to close t]
    B --> L[Label: open t+1<br/>to open t+6]
    F --> S[Walk-forward folds<br/>purge + embargo]
    L --> S
    S --> T[Training window only:<br/>clip, scale, select,<br/>Optuna on inner folds]
    T --> M[naive, logistic,<br/>LightGBM, MLP]
    M --> P[Out-of-sample<br/>probabilities]
    P --> Q[Log loss against naive]
    P --> H[honest-backtester<br/>with costs]
    Q --> V[Block bootstrap intervals<br/>and verdict]
    H --> V
```

| File in `src/mlwf/` | Job |
|---|---|
| `data.py` | Aligned panel, loader that refuses gaps, synthetic generator |
| `features.py`, `labels.py` | Eleven scale-free features; the tradable five-session label |
| `splits.py` | Walk-forward folds, purge, embargo, inner folds for tuning |
| `models.py`, `lgbm.py` | The four models and their search spaces |
| `walkforward.py` | Fits everything per fold, returns out-of-sample probabilities |
| `backtest.py` | Positions from probabilities, run through honest-backtester |
| `evaluate.py` | Metrics, bootstrap, decision rule |
| `report.py`, `runlog.py`, `cli.py` | Results files, run log, commands |

## Design decisions

- **The label starts at the next open**, the first price a decision at the close can get. Measuring from
  the close would count an overnight gap nobody can trade.
- **The future is cut off, not just ignored.** A development run never holds bars of the final test. Tests
  replace all future bars and require bit-identical past features and predictions, tuning included.
- **Two conditions for success.** A better forecast that earns nothing after costs is not a success, and
  neither is profit without a better forecast.
- **One session is one observation.** Symbols move together, so losses are averaged per session before the
  block bootstrap. Three models mean three chances to be lucky, so the intervals are Bonferroni-adjusted.
- **LightGBM runs in its own process.** On macOS its OpenMP runtime and PyTorch's abort each other.
  Nothing has to be installed with Homebrew.

[ARCHITECTURE.md](ARCHITECTURE.md) has the details and the alternatives.

## Reproducibility

On one machine, two runs give byte-identical results files for all models (tested). Across platforms:

| Model | Expected agreement with `results/` |
|---|---|
| Synthetic data, naive, logistic | log loss within 1e-6; double precision, no threads |
| LightGBM, MLP | log loss within 0.005, annual return within 3 percentage points, same verdict |

`mlwf demo --check` applies these limits, which are defined in `report.py`. The committed results come from
macOS on Apple silicon. Agreement on Linux is what CI checks; it had not been observed when v0.1.0 was
tagged.

## Development

```bash
uv run pytest          # under a minute
uv run ruff check . && uv run ruff format --check . && uv run mypy
```

## Known limitations

- Ten funds picked in 2027 because they are large today: this is selection with hindsight.
- Three years of final test data can only reveal a fairly strong effect.
- The rule "long if p > 0.5" hardly ever reacted to the models on real data, so the money comparison was
  not informative there. Any other rule needs a new spec and new test data.
- Costs are fixed in basis points. There is no market impact, no interest on cash and no tax.
- Daily bars, long or flat, one account per symbol, US equity sessions only.
- Prices in features and labels are floats. Cash and positions are `Decimal`, inside honest-backtester.

Research code, not financial advice. MIT license.
