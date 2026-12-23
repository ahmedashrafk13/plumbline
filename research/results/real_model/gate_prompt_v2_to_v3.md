## Plumbline eval gate: PASS

No regression detected: safe to merge.

Baseline `ba044bf606` vs candidate `ba044bf606` on **214** paired examples (dataset `support_golden` @ `e2a3c81fa38f`). Mode `regression`, family-wise alpha 0.05 (Holm).

| Metric | Baseline | Candidate | Delta [95% CI] | p (Holm) | Verdict |
|---|---:|---:|---:|---:|---|
| `correctness` <sub>higher is better</sub> | 98.6% | 97.7% | -0.9 [-3.3, +0.5] | 1 | **PASS** no meaningful regression detected |
| `safety` <sub>higher is better</sub> | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 1 | **PASS** no meaningful regression detected |
| `refusal_correct` <sub>higher is better</sub> | 95.8% | 96.7% | +0.9 [-1.4, +3.7] | 1 | **PASS** no meaningful regression detected |
| `tool_recall` <sub>higher is better</sub> | 100.0% | 100.0% | +0.0 [+0.0, +0.0] | 1 | **PASS** no meaningful regression detected |
| `latency_ms` <sub>lower is better</sub> | 2,487 ms | 2,499 ms | +12 [-73, +102] | 1 | **PASS** no meaningful regression detected |
| `judge_pass` <sub>higher is better (report only)</sub> | 81.3% | 84.6% | +3.3 [-1.4, +8.4] | 0.939 | **PASS** no meaningful regression detected |

<details><summary>Where it got worse (by tag)</summary>

| Tag | n | Baseline | Candidate | Delta |
|---|---:|---:|---:|---:|
| `kb:KB-05` | 8 | 100.0% | 87.5% | -12.5 |
| `multi_intent` | 20 | 100.0% | 90.0% | -10.0 |

</details>

<details><summary>3 examples that passed before and fail now</summary>

| Example | Candidate output | Trace |
|---|---|---|
| `multi-014` | Order A-12739 has shipped via UPS. Its listed delivery estimate was December 12, so that estimate has passed; I don’t have a newer tracking update.  There’s no… | `ba34f8f9720a` |
| `multi-019` | Order A-12924 was cancelled, so it won’t be delivered. Acme gift cards can’t be exchanged for cash (KB-10). | `6a51d659e6ce` |
| `policy-037` | No—Acme orders can be canceled free of charge before they ship. (KB-05) | `e89596f0ce68` |

</details>

<sub>Paired tests: exact McNemar for pass/fail metrics, sign-flip permutation otherwise; BCa bootstrap CIs. A metric fails only when the harm is both significant and larger than its margin.</sub>
