# Architecture

## Data flow

`Panel` holds five arrays of shape (sessions, symbols). Features add a third axis, labels do not. A fold is
a pair of session ranges. Everything between the panel and the probabilities is a pure function of the
panel, the configuration and the seed, which is why two runs can be compared byte by byte.

## When is something known?

Session `t` is the row index. A daily bar carries the session date as `ts`, which is hours before its close.
The code never compares `ts` with a clock. It uses positions:

| Event | Session |
|---|---|
| Features of `t` are known, decision | close of `t` |
| Order is filled | open of `t+1` |
| Label of `t` is complete | open of `t+1+h` |

`label_end(t) = t + 1 + h` is the only place where this is defined. The purge uses it.

## Purge and embargo

A training session `t` is used before a test range starting at `s` only if `label_end(t) + embargo < s`.
Without the purge, the last training labels would contain prices from the test period. The embargo is a
margin: features look back up to 63 sessions, so neighbouring rows are similar. In a walk-forward split
training always precedes testing, and the embargo is therefore placed before the test range. In combinatorial
cross-validation it would be needed after it.

Combinatorial purged cross-validation uses data more efficiently, but trains on data from after the test
range. Walk-forward is what a user of the model could have done, so it was preferred.

Inner folds for tuning follow the same rule inside the training window. `_tune` receives a training range
and has no access to the outer test range.

## Two ways to cut off the future

1. `predict` shortens the panel to the end of the evaluated period before computing anything. The labels of
   the last sessions become unknown and are left out of the log loss.
2. The real-data script downloads the final test years only after the development run has finished.

The leakage tests replace all bars after a random session by random numbers. A test with two deliberately
leaking features checks that the check itself works, and another one checks that features react to the
newest closed bar, because a stale feature would pass as well.

## Judging

- **Log loss** and not accuracy: it uses the whole probability and is not blind to changes that do not
  cross 0.5.
- **Money** through honest-backtester: event by event, `Decimal`, fills at the next open, costs on each
  fill. The engine passes prices but no account state to a strategy. To invest "all equity", `LongFlat`
  keeps its own cash balance from the same cost model. A property test compares it with the engine's ledger.
- **Block bootstrap.** Labels overlap by up to five sessions. Resampling single days gives intervals that
  are far too narrow; a test shows this on moving averages. Percentile intervals are simple and somewhat
  too narrow for short samples. The calibration table shows how the whole rule behaves.
- **Bonferroni** is conservative for correlated models. It needs no further assumption.

## Models

- Logistic regression is 20 lines of Newton's method in NumPy. scikit-learn would bring a third OpenMP
  runtime into the process for one model. A test checks that the solution is a minimum.
- The network averages three random starts, because a single start of a small network on noisy labels
  depends visibly on the seed.
- Optuna uses random search. Its proposals do not depend on earlier scores, so a tiny numeric difference
  between platforms cannot change which parameters are tried. With 6 to 20 trials there is little for a
  smarter sampler to learn.

## LightGBM and PyTorch in one program

LightGBM's macOS wheel links to `libomp.dylib` without shipping it and looks in Homebrew's folder.
PyTorch ships its own copy. With Homebrew's libomp installed, importing both ends in "OMP: Error #15" and
an abort, in either import order. Without it, LightGBM does not load.

| Option | Why not |
|---|---|
| `KMP_DUPLICATE_LIB_OK=TRUE` | The runtime's own message warns of crashes and silently wrong results |
| `brew install libomp` | A system change for every user, and it leads to the abort above |
| Rewriting the library's search path | Breaks the code signature, has to be repeated after each install |
| **A worker process for LightGBM** | Chosen |

`lgbm.py` starts one worker with PyTorch's library folder on `DYLD_LIBRARY_PATH`. The worker never imports
torch. A test inspects the loaded libraries and expects exactly one OpenMP runtime, from the locked
environment. Passing the arrays between processes costs milliseconds.

## Dependencies

`uv.lock` covers macOS arm64 and Linux x86-64. On Linux, torch comes from PyTorch's CPU index, which avoids
the CUDA packages. On macOS the normal PyPI wheel is used. honest-backtester is a vendored wheel with its
source commit in `vendor/README.md`. market-data-pipeline is not a dependency: only its file format is used.

## Left out

Feature importance, more features, model ensembles, position sizing by confidence. Each of them adds
choices that can be fitted to noise, and none is needed to answer the question.
