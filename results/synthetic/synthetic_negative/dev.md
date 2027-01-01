### synthetic-negative, dev

Decisions 2018-01-01 to 2020-09-30, 712 sessions with a known label, 55.6% of labels are up. 57 model variants were fitted for tuning. Buy and hold: 17.5% p.a. after costs.

| Model | Log loss | Brier | AUC | Accuracy | Gain over naive, 98.3% CI |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6882 | 0.2475 | 0.500 | 55.6% | - |
| logistic | 0.6884 | 0.2476 | 0.472 | 55.6% | -0.0002 [-0.0005, +0.0001] |
| lightgbm | 0.6890 | 0.2479 | 0.503 | 55.2% | -0.0008 [-0.0040, +0.0024] |
| mlp | 0.6910 | 0.2489 | 0.481 | 54.4% | -0.0028 [-0.0060, +0.0004] |

| Model | Net return p.a. | Sharpe | Max drawdown | Exposure | Trades | Costs p.a. | Net gain over naive, % p.a., 98.3% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 17.5% | 1.69 | 9.1% | 99.7% | 12 | 0.02% | - | baseline |
| logistic | 17.5% | 1.69 | 9.1% | 99.7% | 12 | 0.02% | +0.0 [+0.0, +0.0] | no evidence |
| lightgbm | 17.7% | 1.75 | 9.2% | 95.1% | 54 | 0.09% | +0.1 [-1.4, +2.0] | no evidence |
| mlp | 16.1% | 1.62 | 9.1% | 94.5% | 66 | 0.11% | -1.3 [-3.3, +0.4] | no evidence |

| Net return p.a. at costs x | 0 | 1 | 2 | 5 |
| --- | --- | --- | --- | --- |
| naive | 17.5% | 17.5% | 17.5% | 17.4% |
| logistic | 17.5% | 17.5% | 17.5% | 17.4% |
| lightgbm | 17.8% | 17.7% | 17.6% | 17.3% |
| mlp | 16.2% | 16.1% | 15.9% | 15.6% |

**Negative result: no model beat the naive baseline after costs.**
