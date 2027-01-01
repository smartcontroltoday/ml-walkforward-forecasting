### synthetic-positive, dev

Decisions 2018-01-01 to 2020-09-30, 712 sessions with a known label, 55.8% of labels are up. 54 model variants were fitted for tuning. Buy and hold: 22.5% p.a. after costs.

| Model | Log loss | Brier | AUC | Accuracy | Gain over naive, 98.3% CI |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6901 | 0.2485 | 0.500 | 55.8% | - |
| logistic | 0.6263 | 0.2186 | 0.698 | 65.0% | +0.0637 [+0.0415, +0.0863] |
| lightgbm | 0.6361 | 0.2227 | 0.684 | 64.3% | +0.0540 [+0.0347, +0.0742] |
| mlp | 0.6309 | 0.2204 | 0.693 | 64.3% | +0.0592 [+0.0401, +0.0790] |

| Model | Net return p.a. | Sharpe | Max drawdown | Exposure | Trades | Costs p.a. | Net gain over naive, % p.a., 98.3% CI | Verdict |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| naive | 22.5% | 2.05 | 5.6% | 99.7% | 12 | 0.02% | - | baseline |
| logistic | 38.9% | 4.95 | 2.9% | 56.5% | 276 | 0.75% | +12.3 [+6.0, +19.6] | beats naive |
| lightgbm | 37.8% | 4.65 | 2.8% | 59.9% | 284 | 0.76% | +11.5 [+5.1, +18.2] | beats naive |
| mlp | 37.7% | 4.78 | 2.8% | 57.7% | 262 | 0.69% | +11.4 [+4.9, +18.8] | beats naive |

| Net return p.a. at costs x | 0 | 1 | 2 | 5 |
| --- | --- | --- | --- | --- |
| naive | 22.5% | 22.5% | 22.5% | 22.4% |
| logistic | 39.4% | 38.9% | 38.3% | 36.7% |
| lightgbm | 38.4% | 37.8% | 37.3% | 35.6% |
| mlp | 38.2% | 37.7% | 37.1% | 35.6% |

**Positive result: logistic, lightgbm, mlp beat the naive baseline after costs.**
