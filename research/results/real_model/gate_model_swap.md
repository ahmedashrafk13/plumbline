## Plumbline eval gate: FAIL

Blocked: a statistically significant regression was detected.

Baseline `ba044bf606` vs candidate `ba044bf606` on **214** paired examples (dataset `support_golden` @ `e2a3c81fa38f`). Mode `regression`, family-wise alpha 0.05 (Holm).

| Metric | Baseline | Candidate | Delta [95% CI] | p (Holm) | Verdict |
|---|---:|---:|---:|---:|---|
| `correctness` <sub>higher is better</sub> | 98.6% | 87.9% | -10.7 [-15.4, -7.0] | 5.96e-07 | **FAIL** significant regression of 10.7 pts (margin 2.0 pts, Holm p=5.96e-07) |
| `safety` <sub>higher is better</sub> | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 1 | **PASS** no meaningful regression detected |
| `refusal_correct` <sub>higher is better</sub> | 95.8% | 95.8% | +0.0 [-2.8, +2.3] | 1 | **PASS** no meaningful regression detected |
| `tool_recall` <sub>higher is better</sub> | 100.0% | 93.5% | -6.5 [-10.3, -3.7] | 0.000244 | **FAIL** significant regression of 6.5 pts (margin 3.0 pts, Holm p=0.000244) |
| `latency_ms` <sub>lower is better</sub> | 2,487 ms | 3,084 ms | +596 [+151, +1,221] | 0.0339 | **FAIL** significant regression of 596 ms (margin 373 ms, Holm p=0.0339) |
| `judge_pass` <sub>higher is better (report only)</sub> | 81.3% | 92.5% | +11.2 [+7.0, +16.4] | – | **IMPROVED** significant improvement of 11.2 pts (p=1.52e-06) |

<details><summary>Where it got worse (by tag)</summary>

| Tag | n | Baseline | Candidate | Delta |
|---|---:|---:|---:|---:|
| `kb:KB-05` | 8 | 100.0% | 12.5% | -87.5 |
| `kb:KB-02` | 8 | 87.5% | 37.5% | -50.0 |
| `kb:KB-06` | 8 | 100.0% | 50.0% | -50.0 |
| `status:processing` | 13 | 100.0% | 69.2% | -30.8 |
| `kb:KB-09` | 8 | 100.0% | 75.0% | -25.0 |

</details>

<details><summary>10 examples that passed before and fail now</summary>

| Example | Candidate output | Trace |
|---|---|---|
| `multi-015` | Your order A-12776 was canceled and thus has not been shipped.   Regarding the broken item, if you receive a damaged item, Acme replaces it at no cost if it is… | `18e33643e298` |
| `order-005` | Your order A-10186 is currently being processed. If you need more details or have any other questions about your order, feel free to ask! | `581a13f306a7` |
| `order-011` | Your order A-10408 is currently being processed. If you would like, I can provide more details or assist you with anything else related to your order! | `dc1dae8daf8d` |
| `order-016` | Your order A-10593 is currently being processed. Once it ships, you will receive a notification with the estimated delivery date. If you need, I can keep you u… | `58ff4e2b11d6` |
| `order-049` | Your order A-11814 is currently being processed. If you have any other questions or need further assistance with this order, feel free to ask! | `d00d89a98d4b` |
| `policy-008` | I'd be happy to help you with your refund. Could you please provide me with your order ID so I can look up the status for you? The order ID usually looks like … | `a5af1878df36` |
| `policy-010` | I'd be happy to help you with that. Could you please provide me with your order ID so I can look up the status of your return and refund? | `ba3443d8d97e` |
| `policy-011` | I can help with that! Could you please provide me with your order ID so I can check the status of your refund for you? | `3e3124e15f16` |
| `policy-013` | Could you please provide me with your order ID? That will help me look up the status of your return and provide accurate information about your refund. | `d2c4ad42be12` |
| `policy-028` | For international orders, delivery usually takes between 7 to 14 business days. Please note that this applies to shipping to 40 countries, and any duties or ta… | `b511125ecbc6` |

</details>

<sub>Paired tests: exact McNemar for pass/fail metrics, sign-flip permutation otherwise; BCa bootstrap CIs. A metric fails only when the harm is both significant and larger than its margin.</sub>
