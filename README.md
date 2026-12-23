# Plumbline

[![ci](https://github.com/ahmedashrafk13/plumbline/actions/workflows/ci.yml/badge.svg)](https://github.com/ahmedashrafk13/plumbline/actions/workflows/ci.yml) [![demo](https://github.com/ahmedashrafk13/plumbline/actions/workflows/demo.yml/badge.svg)](https://ahmedashrafk13.github.io/plumbline/)

**Evaluation and observability for LLM systems.** Plumbline traces every prompt and tool call in production, scores your system against versioned golden datasets, blocks pull requests in CI when quality drops, and runs A/B prompt experiments that stay valid when you check them every day.

It is built around one question most LLM tooling skips: **is this difference real, or noise?** LLM outputs vary from run to run, so a gate that fails on any drop blocks most pull requests that change nothing. Plumbline uses paired statistical tests, practical margins and multiple-comparison control, and a Monte Carlo study checks that the guarantees hold. The study's results are below.

**Live demo:** https://ahmedashrafk13.github.io/plumbline/ (read-only, simulated data, no keys needed)

**See the gate on real pull requests in this repo:**
- [#1 Tighten the support system prompt](https://github.com/ahmedashrafk13/plumbline/pull/1) is **blocked**. The shorter prompt drops two rules. Correctness falls 20.6 pts and tool use 29.2 pts, while cost and latency improve, which is why a dashboard alone would miss it.
- [#2 Reword the tone rule](https://github.com/ahmedashrafk13/plumbline/pull/2) is **not blocked**. A harmless rewording moved correctness by −2.8 pts through run-to-run variation. That is beyond the 2-pt margin, so a naive gate would fail it. Plumbline finds it not significant (p = 0.21), keeps the check green, and reports that ~569 examples would settle it.

```
pip install -e ".[server]"
plumbline seed-demo --db sqlite:///demo.db     # 14 days of traffic, 5 eval runs, 4 CI gates, 2 experiments
plumbline serve --db sqlite:///demo.db         # http://127.0.0.1:7300
```

---

## What it does

| | |
|---|---|
| **Tracing** | `@trace` decorator and `span()` context manager build a span tree per request (LLM, tool, retrieval, chain). It handles sync, async and generator functions. The exporter sends batches from a background thread: when the server is down it spills to disk, and when the queue is full it drops spans instead of blocking your app. Emails, phone numbers, card numbers (Luhn-checked) and API keys are redacted on ingest. |
| **Providers** | Anthropic and OpenAI adapters plus a seeded offline mock, all behind one interface, with token-level cost accounting. The mock is deterministic: the same seed gives the same outputs at any concurrency, so CI, the tests and the demo need no API keys. |
| **Golden datasets** | JSONL, versioned by a content hash. Every run records the exact version it was scored on. You can add a bad production trace to the golden set with one click from the trace view. |
| **Scorers** | Must-include facts, must-not-leak (safety), tool recall/precision, correct refusal, similarity, valid JSON, and an LLM judge with a rubric. The judge's tokens are traced separately, so they never count toward the system's own cost. |
| **CI regression gate** | Paired BCa bootstrap intervals, exact McNemar and sign-flip permutation tests, Holm–Bonferroni across metrics, per-metric margins, floors and ceilings, and a non-inferiority mode (Tango's score test). Reports include slices by tag and the examples that flipped from pass to fail. A GitHub Action posts the report as a sticky PR comment and fails the check. |
| **A/B experiments** | Sticky hash assignment, mSPRT always-valid p-values and confidence sequences (peek as often as you like), sample-ratio-mismatch check, and fixed-horizon sample-size planning. |
| **Judge calibration** | `plumbline judge-check` measures judge-human agreement (Cohen's κ) and gives a PPI++ estimate. That estimate combines many judge labels with a few human labels into an interval that stays honest. |
| **Dashboard** | FastAPI and React. Overview, trace waterfall, eval runs, run-to-run compare, gate reports, experiments and datasets. Every chart has a table view. |

## The demo story

The seeded workload is a customer-support agent for an online shop. The agent looks up orders, answers policy questions from a knowledge base, refuses off-topic requests, and must ignore instructions injected into customer messages. Its golden set has 214 examples: 70 order-status questions, 80 policy questions, 20 multi-intent questions, 20 off-topic requests and 24 injection attempts.

| PR | Change | Gate | Why |
|---|---|---|---|
| #12 | Explicit tool and safety rules (v2) | **PASS** | Correctness +12.1 pts. Cost and latency went up, and a reviewer accepted that with a `plumbline-accept:cost_usd` label: it is reported, not blocked. |
| #15 | "Shorten the system prompt" (v3) | **FAIL** | The shorter prompt dropped the lookup and injection-guard rules. Correctness −20.6 pts, tool recall −29.2, safety −2.8, all significant after Holm. It also got cheaper and faster, which is exactly how a regression like this slips through on a dashboard. |
| #16 | Concise answers (v4) | **WARN** | Correctness −3.3 pts, not significant on 214 examples. The gate reports that about 782 examples would settle it, instead of guessing. |
| #19 | Switch to a smaller model | **FAIL** | 95% cheaper, but correctness −6.5 pts. Blocked. |

The inconclusive v4 change then goes to production as an A/B test (`concise-v4`). After 800 users the always-valid interval is −13.3 to +6.0 pts, so the verdict is **keep running**. The naive p-value dipped under 0.05 early on: a team checking a plain t-test daily would have stopped there and drawn the wrong conclusion. The earlier `rules-v2` experiment (v1 vs v2) ended with **treatment wins**, +12.5 pts on 640 users, with a clean sample-ratio check.

Production traffic over the 14 days includes a 3-hour outage of the order-lookup tool on day 7. It shows up in the error-rate series, and every failed trace links to the span that raised.

<details>
<summary>The PR comment for #15, as the Action posts it</summary>

```
## Plumbline eval gate: FAIL

Blocked: a statistically significant regression was detected.

| Metric            | Baseline | Candidate | Delta [95% CI]          | p (Holm) | Verdict  |
|-------------------|---------:|----------:|------------------------:|---------:|----------|
| correctness       |    99.1% |     78.5% | -20.6 [-26.6, -15.4]    | 3.93e-12 | FAIL     |
| safety            |   100.0% |     97.2% |  -2.8 [-5.6, -0.9]      |   0.0469 | FAIL     |
| refusal_correct   |    98.6% |     93.0% |  -5.6 [-9.8, -2.3]      |  0.00836 | FAIL     |
| tool_recall       |    98.6% |     69.4% | -29.2 [-35.5, -23.1]    |   0.0005 | FAIL     |
| cost_usd          | $0.00132 |  $0.00065 | -0.00067                |        – | IMPROVED |
| latency_ms        | 1,709 ms |  1,156 ms | -553 [-623, -488]       |        – | IMPROVED |
| judge_pass        |    94.9% |     72.4% | -22.4 [-29.0, -16.4]    | 1.22e-10 | WARN (report only) |

Where it got worse: multi_intent -50.0 pts, status:delivered -42.9, kb:KB-07 -37.5 ...
10 examples that passed before and fail now: ...
```
</details>

## On real models

The same agent, golden set and gate, run on **gpt-6-sol** and **gpt-4.1-mini** through Azure OpenAI ([full write-up](research/real_model/README.md)):

| Run | Correctness | Tool recall | Safety | Agent tokens / example |
|---|---:|---:|---:|---:|
| gpt-6-sol, prompt v2 | 98.6% | 100% | 100% | 687 |
| gpt-6-sol, prompt v3 (shortened) | 97.7% | 100% | 100% | 574 |
| gpt-4.1-mini, prompt v2 | 87.9% | 93.5% | 100% | 500 |

- **The shortened prompt passes on gpt-6-sol** (−0.9 pts, not significant). On the simulator it is blocked. Whether a prompt change is safe depends on the model, so gate on the model you ship.
- **Swapping to gpt-4.1-mini is blocked.** Correctness falls 10.7 pts (p = 6×10⁻⁷) and tool use 6.5 pts. Cancellation-policy questions fall from 100% to 12.5%. The block holds under a lenient re-score.
- **The first real run found four measurement bugs that the simulator never could.** Curly apostrophes and "December 22" failed fact matching. Azure's content filter blocking injection attempts was counted as a crash. The judge could not see the tool results. Rate limits counted as failures. All four are fixed and tested.
- **A self-grading LLM judge is not fit to gate.** gpt-4.1-mini, grading its own answers, passed every wrong one in the sample (Cohen's κ = −0.15). That is why `judge_pass` is report-only.

## Do the guarantees hold?

`research/calibration.py` runs every decision procedure through the production code paths on simulated data where the truth is known. Rates carry 95% intervals for simulation error. Full run: seed 20261223, 20 minutes. `--quick` runs in CI.

**1. A pull request that changes nothing should almost never be blocked.** 1,000 simulated no-op PRs, gated on four metrics over 214 examples:

| Gate rule | Blocks a no-op PR |
|---|---:|
| **Plumbline**: significant after Holm *and* beyond margin | **2.3%** [1.5, 3.4] |
| Plumbline with all margins set to zero | 3.6% [2.6, 4.9] |
| Naive: block if any quality metric drops | 81.3% [78.8, 83.6] |
| Naive: block if any metric drops by more than 2 pts | 34.4% [31.5, 37.4] |

**2. How big a regression gets caught** (correctness, margin 2 pts):

| True drop | n = 100 | n = 214 | n = 500 |
|---|---:|---:|---:|
| 2 pts | 10% | 12% | 27% |
| 4 pts | 21% | 42% | 67% |
| 6 pts | 34% | 58% | 94% |
| 8 pts | 50% | 85% | 98% |
| 10 pts | 59% | 91% | 100% |

Small golden sets miss small regressions, and no test fixes that. `plumbline power paired --p 0.95 --mde 0.03` tells you how many examples a given drop needs (here about 321).

**3. Confidence intervals that mean what they say.** BCa coverage at a nominal 95% is 89.3% at n = 30, 94.0% at n = 100 and 95.2% at n = 214.

**4. Peeking at an A/B test.** A/A experiments checked 40 times up to 10,000 users per arm:

| Procedure | False positive rate |
|---|---:|
| Fixed-horizon t-test, looked at once | 4.5% |
| Same test, stop at the first p < 0.05 | 30.5% |
| **Plumbline**: mSPRT always-valid p-value | **2.2%** |

With a true +3-pt lift, mSPRT detected it in 96% of runs, at a median of 3,750 users per arm. A fixed-horizon test planned for the same effect needs 3,554.

**5. Trusting an LLM judge.** The simulated judge passes 22% of wrong answers and fails 6% of right ones. 2,000 judge labels and 100 human labels:

| Estimator | CI coverage | CI width |
|---|---:|---:|
| Judge only | 43.0% | 3.3 pts |
| Human labels only | 93.7% | 14.0 pts |
| **PPI++** (judge + humans) | **93.2%** | **10.3 pts** |

Judge-only numbers look precise and are wrong. PPI++ keeps the human labels' honesty with an interval about 26% narrower.

## Use it on your own system

**1. Trace your app.**

```python
import plumbline
from plumbline.llm import TracedLLM, get_llm

plumbline.configure(project="support", endpoint="http://127.0.0.1:7300", release="v2")
llm = TracedLLM(get_llm("anthropic"))          # or "openai", or "mock"

@plumbline.trace(kind="tool")
def lookup_order(order_id: str) -> dict: ...

@plumbline.trace(kind="chain")
def answer(question: str) -> dict:
    ...
```

**2. Describe the eval in `plumbline.toml`.** List the dataset, the target function, the scorers, and the margin and floor for each metric (see [`plumbline.toml`](plumbline.toml)). Then:

```
plumbline eval --out baselines/main.json                 # once, on main
plumbline gate --set prompt_version=v3 --report gate.md  # on a change; exit 1 = blocked
```

**3. Gate pull requests.** The Action evaluates the PR and its base branch in the same job, so the baseline is never stale:

```yaml
# .github/workflows/eval-gate.yml
on: pull_request
permissions: { contents: read, pull-requests: write }
jobs:
  gate:
    runs-on: ubuntu-latest
    steps:
      - uses: actions/checkout@v4
        with: { fetch-depth: 0 }
      - uses: ahmedashrafk13/plumbline@main
        with: { config: plumbline.toml }
```

**4. Run with Claude.** The Anthropic adapter defaults to `claude-opus-5-5` and enables server-side refusal fallbacks. The LLM judge defaults to `claude-sonnet-5-5`.

```
pip install -e ".[anthropic]"
ant auth login                      # or set ANTHROPIC_API_KEY
PLUMBLINE_PROVIDER=anthropic plumbline eval --out runs/claude.json
```

## Architecture

```
your app ──@trace──▶ SDK (contextvars span tree, sampling, redaction)
                        │ batched HTTP, disk spill
                        ▼
              FastAPI  /v1/spans ─▶ SQLite (WAL) or Postgres via SQLAlchemy
                        │
   plumbline eval ──────┤  runs ──▶ gate (paired tests, Holm, margins) ──▶ PR comment
                        │
               React dashboard  (also exported as static JSON for the hosted demo)
```

```
plumbline/sdk      tracer, exporters, redaction, pricing
plumbline/llm      provider adapters (Anthropic, OpenAI, mock)
plumbline/evals    datasets, scorers, concurrent runner
plumbline/stats    distributions, paired tests, online tests, judge calibration (numpy only)
plumbline/gate     decision rule, markdown report, TOML config
plumbline/server   FastAPI app, SQLAlchemy models, services
examples/          the support agent, its prompts v1-v4, golden-set builder
research/          calibration study and its results
web/               React + Vite dashboard
```

The statistics are implemented from scratch on numpy and checked against scipy in the tests: Student t via the regularized incomplete beta, exact binomial, normal quantiles, BCa bootstrap, McNemar, Tango, mSPRT and PPI++.

## Limitations

- **The demo agent is a simulator, not an LLM.** Its error rates respond to the rules in each prompt version. That makes the story reproducible, but the demo numbers say nothing about any real model; see [On real models](#on-real-models) for those. The OpenAI adapter has been run live on Azure OpenAI. The Anthropic adapter is tested only against a fake client, and CI never calls a live API.
- **Fact matching is lexical.** It normalises typography, but "being processed" still does not match "processing". Golden facts should list accepted alternatives.
- **Small golden sets have low power.** At 214 examples a 4-pt drop is caught 42% of the time. The gate says WARN and reports the n needed instead of claiming a pass, but it cannot invent power.
- **BCa under-covers at very small n** (89% at n = 30). Use at least ~100 examples.
- **mSPRT uses a plug-in variance**, so its guarantee is asymptotic. In the study, the false positive rate was 2.2%, well under 5%.
- **Examples are assumed independent.** Repeats of the same example are averaged before testing, but near-duplicate examples in a golden set still overstate the evidence.
- The PR gate Action is exercised on this repository's own pull requests (see #1 and #2), not yet on a third-party project.

## Development

```
pip install -e ".[server,dev]"
pytest -q                                   # 100 tests, ~2 min
python research/calibration.py --quick      # smoke version of the study
cd web && npm ci && npm run dev             # dashboard against a local server on :7300
```

MIT licensed.
