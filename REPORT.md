# Report

Two separate things are reported here. Part A is a test of the pipeline on invented data. Part B is one
experiment on market data. Numbers are copied from the files named in each section.

## Part A: does the pipeline give the right answer when the answer is known?

Source: `uv run mlwf demo`, results in `results/synthetic/`.

Six symbols, 1,500 sessions, three test folds, 54 tuned variants per control. Volume follows a hidden
state. In the positive control that state also moves the next session's return, in the negative control it
does not.

- **Positive control:** all three models beat the baseline in log loss and after costs. Gains in log loss
  are between +0.0540 and +0.0637, and all intervals are well above zero.
- **Negative control:** no model is declared better. LightGBM earned 17.7% a year against 17.5% for the
  baseline, which looks like a small win. Its interval [-1.4, +2.0] shows that it is not one.

Repeated on 30 data sets per row (`results/calibration.md`): no false positive without a signal, 6 of 30
detections at strength 0.1, 29 of 30 at 0.2. Zero out of 30 is still compatible with a true false positive
rate of up to about 10% (95% confidence). The signal strength is a unit of the generator and cannot be
translated directly into markets.

## Part B: weekly direction of ten US ETFs

Spec: `docs/EXPERIMENT_SPEC.md`, committed before any bar was requested. Configuration:
`configs/real_etf.toml`. Log: `results/real/run_log.jsonl`.

### Final test, 2024-01-02 to 2026-12-30

Source: `results/real/final.md`. 746 sessions with a known label, 56.6% of labels are up.

| Model | Log loss | AUC | Accuracy | Gain over naive, 98.3% CI | Net return p.a. | Net gain over naive, % p.a. |
| --- | --- | --- | --- | --- | --- | --- |
| naive | 0.6848 | 0.500 | 56.6% | - | 14.1% | - |
| logistic | 0.6847 | 0.519 | 56.6% | +0.0000 [-0.0008, +0.0008] | 14.1% | +0.0 [+0.0, +0.0] |
| lightgbm | 0.6855 | 0.510 | 56.6% | -0.0008 [-0.0039, +0.0025] | 14.1% | +0.0 [+0.0, +0.0] |
| mlp | 0.6862 | 0.504 | 56.6% | -0.0015 [-0.0052, +0.0023] | 14.1% | +0.0 [+0.0, +0.0] |

**By the rule in the spec this is a negative result.** No interval lies above zero, for forecasts or for
money.

### Development years, 2019 to 2023

Source: `results/real/dev.md`. These results do not decide anything, and they point the same way.

| Model | Log loss | AUC | Gain over naive, 98.3% CI | Net return p.a. | Net gain over naive, % p.a. |
| --- | --- | --- | --- | --- | --- |
| naive | 0.6863 | 0.500 | - | 11.1% | - |
| logistic | 0.6870 | 0.510 | -0.0007 [-0.0022, +0.0005] | 11.1% | +0.0 [+0.0, +0.0] |
| lightgbm | 0.6876 | 0.513 | -0.0013 [-0.0040, +0.0010] | 10.9% | -0.2 [-0.6, +0.0] |
| mlp | 0.6884 | 0.499 | -0.0022 [-0.0083, +0.0036] | 10.7% | -0.4 [-3.3, +2.0] |

### How to read it

- **56.6% accuracy is not skill.** It is the share of weeks in which these funds rose. Always saying "up"
  scores the same, and so does every model.
- **14.1% a year is not skill either.** It is the return of holding the funds. Without the naive baseline
  in the table, both numbers would look like a finding.
- **The money comparison had nothing to compare.** In the final test every model gave more than 0.5 at
  every decision, so all four accounts made the same 20 trades. The rule "long if p > 0.5" is the natural
  one for a direction forecast, but it is insensitive when the base rate is above one half and forecasts
  stay near it. This weakness was visible only afterwards. Changing the rule now and testing on the same
  years would be the mistake this project is about, so the rule stays and the weakness is reported.
- **The forecast comparison is informative.** The upper ends of the intervals rule out, at this confidence
  level, log loss gains above 0.0025 for any of the three models over these years.
- **AUC of 0.519 for the logistic model** is not evidence. The spec names it as information only, and it
  was not tested for significance.

No demonstrated advantage is not proof that none exists. The test covers one universe, one horizon, eleven
price and volume features and three years.

### Runs and variants

- One final run (180 tuned variants) and two development runs (300 each) with the same configuration.
- The second development run checked reproducibility after the final test. It gave byte-identical files.
  Its log entry says `"clean": false`, because the amendment to the spec was not committed yet; code and
  configuration were unchanged.
- Before the spec was committed, the same configuration ran once on a synthetic random walk, to check that
  it works and how long it takes.
- The final test ends one session earlier than planned. See "Amendments" in the spec.

### Limits

- The funds were chosen with hindsight. All of them survived.
- The final period is unseen by the models, but not by the people and tools that wrote the code.
- Adjusted prices are restated after later dividends. Features do not depend on the price level, but a
  later download can differ by rounding. `data_sha256` in the results identifies the data that were used.
