### real-etf-direction, dev

Decisions 2019-01-02 to 2023-12-29, 1252 sessions with a known label, 56.3% of labels are up. 300 model variants were fitted for tuning. Buy and hold: 11.1% p.a. after costs.

| Model | Log loss | Brier | AUC | Accuracy | Gain over naive, 98.3% CI |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6863 | 0.2466 | 0.500 | 56.3% | - |
| logistic | 0.6870 | 0.2469 | 0.510 | 56.3% | -0.0007 [-0.0022, +0.0005] |
| lightgbm | 0.6876 | 0.2472 | 0.513 | 56.1% | -0.0013 [-0.0040, +0.0010] |
| mlp | 0.6884 | 0.2476 | 0.499 | 56.0% | -0.0022 [-0.0083, +0.0036] |

| Model | Net return p.a. | Sharpe | Max drawdown | Exposure | Trades | Costs p.a. | Net gain over naive, % p.a., 98.3% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 11.1% | 0.71 | 28.7% | 99.8% | 20 | 0.01% | - | baseline |
| logistic | 11.1% | 0.71 | 28.7% | 99.8% | 20 | 0.01% | +0.0 [+0.0, +0.0] | no evidence |
| lightgbm | 10.9% | 0.70 | 28.7% | 99.6% | 32 | 0.02% | -0.2 [-0.6, +0.0] | no evidence |
| mlp | 10.7% | 0.70 | 28.7% | 95.3% | 162 | 0.12% | -0.4 [-3.3, +2.0] | no evidence |

| Net return p.a. at costs x | 0 | 1 | 2 | 5 |
| --- | --- | --- | --- | --- |
| naive | 11.1% | 11.1% | 11.1% | 11.1% |
| logistic | 11.1% | 11.1% | 11.1% | 11.1% |
| lightgbm | 10.9% | 10.9% | 10.9% | 10.8% |
| mlp | 10.8% | 10.7% | 10.6% | 10.3% |

**Negative result: no model beat the naive baseline after costs.**
