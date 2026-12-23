# Calibration results

Generated 2026-12-23 in 1207s (full mode). Rates show 95% Wilson intervals for Monte Carlo error.

## 1. False blocks on no-op changes (A/A, 4 gated metrics)

n = 214 examples, 1000 simulated PRs where nothing changed.

| Gate | Blocks a no-op PR |
|---|---:|
| Plumbline (Holm, alpha 0.05, practical margins) | 2.3% [1.5, 3.4] |
| Plumbline, margins set to 0 | 3.6% [2.6, 4.9] |
| Naive: block if any quality metric drops | 81.3% [78.8, 83.6] |
| Naive: block if any metric drops > 2 pts | 34.4% [31.5, 37.4] |

## 2. Power: chance of blocking a real correctness regression

| True drop | n=100 | n=214 | n=500 |
|---|---:|---:|---:|
| 2 pts | 10% | 12% | 27% |
| 4 pts | 21% | 42% | 67% |
| 6 pts | 34% | 58% | 94% |
| 8 pts | 50% | 85% | 98% |
| 10 pts | 59% | 91% | 100% |

## 3. Bootstrap CI coverage (nominal 95%)

| n | BCa | Percentile |
|---|---:|---:|
| 30 | 89.3% | 91.7% |
| 100 | 94.0% | 94.7% |
| 214 | 95.2% | 95.3% |

## 4. Online A/B: checking the dashboard every day

A/A tests, 40 looks up to 10,000 users per arm, baseline rate 0.7.

| Procedure | False positive rate |
|---|---:|
| Fixed-horizon t-test, looked at once | 4.5% [3.4, 6.0] |
| Same test, stop at first p < 0.05 (peeking) | 30.5% [27.7, 33.4] |
| mSPRT always-valid p-value (Plumbline) | 2.2% [1.5, 3.3] |

With a true +3-pt effect, mSPRT detected it in 96% of runs, stopping at a median of 3,750 users per arm (fixed-horizon design for 80% power: 3,554).

## 5. Estimating quality with a flawed LLM judge

True quality 0.85, judge passes 22% of wrong answers and fails 6% of right ones; 2,000 judge labels, 100 human labels.

| Estimator | 95% CI coverage | Mean CI width | Bias |
|---|---:|---:|---:|
| judge-only (biased) | 43.0% | 3.3 pts | -1.8 pts |
| human-only | 93.7% | 14.0 pts | -0.1 pts |
| ppi++ | 93.2% | 10.3 pts | +0.3 pts |
