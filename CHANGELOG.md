# Changelog

## 0.1.0 - 2027-01-01

First version.

- Panel loader for the Bars contract that refuses gaps and duplicates; synthetic data with an optional
  planted signal.
- Eleven scale-free features, tradable five-session direction label, leakage tests.
- Walk-forward folds with purge and embargo; preprocessing and Optuna tuning inside the training window.
- Naive baseline, logistic regression, LightGBM, small PyTorch network.
- Evaluation after costs through honest-backtester 0.1.0, block bootstrap intervals, fixed decision rule.
- Synthetic positive and negative control with reference results, calibration over many data sets.
- Real-data experiment on ten ETFs under a spec committed in advance: negative result.
