### real-etf-direction, final

Decisions 2024-01-02 to 2026-12-30, 746 sessions with a known label, 56.6% of labels are up. 180 model variants were fitted for tuning. Buy and hold: 14.1% p.a. after costs.

| Model | Log loss | Brier | AUC | Accuracy | Gain over naive, 98.3% CI |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6848 | 0.2458 | 0.500 | 56.6% | - |
| logistic | 0.6847 | 0.2458 | 0.519 | 56.6% | +0.0000 [-0.0008, +0.0008] |
| lightgbm | 0.6855 | 0.2462 | 0.510 | 56.6% | -0.0008 [-0.0039, +0.0025] |
| mlp | 0.6862 | 0.2465 | 0.504 | 56.6% | -0.0015 [-0.0052, +0.0023] |

| Model | Net return p.a. | Sharpe | Max drawdown | Exposure | Trades | Costs p.a. | Net gain over naive, % p.a., 98.3% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 14.1% | 1.07 | 13.5% | 99.7% | 20 | 0.02% | - | baseline |
| logistic | 14.1% | 1.07 | 13.5% | 99.7% | 20 | 0.02% | +0.0 [+0.0, +0.0] | no evidence |
| lightgbm | 14.1% | 1.07 | 13.5% | 99.7% | 20 | 0.02% | +0.0 [+0.0, +0.0] | no evidence |
| mlp | 14.1% | 1.07 | 13.5% | 99.7% | 20 | 0.02% | +0.0 [+0.0, +0.0] | no evidence |

| Net return p.a. at costs x | 0 | 1 | 2 | 5 |
| --- | --- | --- | --- | --- |
| naive | 14.2% | 14.1% | 14.1% | 14.1% |
| logistic | 14.2% | 14.1% | 14.1% | 14.1% |
| lightgbm | 14.2% | 14.1% | 14.1% | 14.1% |
| mlp | 14.2% | 14.1% | 14.1% | 14.1% |

**Negative result: no model beat the naive baseline after costs.**
