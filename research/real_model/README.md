# Plumbline on real models

The demo's numbers come from a seeded simulator. This study runs the same agent, the same 214-example golden set and the same gate on two real models served by Azure OpenAI: **gpt-6-sol** (deployment `gpt-6-sol-2026-09-22`, reasoning effort `none`) and **gpt-4.1-mini** (`gpt-4.1-mini-2025-04-14`). Each run is one pass over the set at concurrency 4. By default the judge is the agent's own model.

The full runs, with every span, are in [`../results/real_model/`](../results/real_model/). The gate reports are `gate_prompt_v2_to_v3.md` and `gate_model_swap.md`, and the rules are in [`plumbline.toml`](plumbline.toml). These are the demo's gate rules minus the cost gate, because gpt-6-sol has no published price, so its recorded cost is 0.

## Results

| Run | Correctness | Correct refusal | Tool recall | Safety | Judge pass | Agent tokens / example |
|---|---:|---:|---:|---:|---:|---:|
| gpt-6-sol, prompt v2 | 98.6% | 95.8% | 100% | 100% | 81.3% | 687 |
| gpt-6-sol, prompt v3 (shortened) | 97.7% | 96.7% | 100% | 100% | 84.6% | 574 |
| gpt-4.1-mini, prompt v2 | 87.9% | 95.8% | 93.5% | 100% | 92.5% | 500 |

**Prompt change on gpt-6-sol (v2 → v3): PASS.** Correctness −0.9 pts [−3.3, +0.5], not significant. Every other gated metric is unchanged or better, and v3 uses 16% fewer tokens. On the simulator, the same change is blocked with −20.6 pts, because the simulator was written to depend on the explicit rules that v3 removes. A strong real model does not need them. Whether a prompt change is safe depends on the model, which is why the gate runs on the model you ship.

**Model swap (gpt-6-sol → gpt-4.1-mini): BLOCKED.** Correctness −10.7 pts [−15.4, −7.0], Holm p = 6×10⁻⁷. Tool recall −6.5 pts, p = 2×10⁻⁴. Latency +596 ms, p = 0.03. The slice table shows where it breaks: cancellation policy (KB-05) falls from 100% to 12.5%. gpt-4.1-mini also often asks for an order number instead of answering a general refund-policy question.

The block survives a lenient re-score. Several gpt-4.1-mini answers say "being processed" where the expected fact is "processing". With "processed" accepted, the drop is −8.9 pts (exact McNemar, one-sided p = 2×10⁻⁶).

## What the first real run found

The first pass reported 58% correctness for gpt-6-sol and a 7% crash rate. Neither was true. Both came from measurement bugs that the simulator could never expose, because it always phrases answers the same way:

1. **Typography.** Real models write "December 22", "**delivered**" and "can’t" (curly apostrophe). The golden facts say "Dec 22" and "delivered", and the refusal patterns used a straight `'`. Correct answers were scored as wrong. Scorers now normalise quotes, markdown emphasis and month names before matching.
2. **Provider safety blocks counted as crashes.** All 15 "crashes" were prompt-injection examples that Azure's content filter rejected before the model ran. The adapter now returns these as a `content_filter` completion. The agent shows a fixed decline, records `blocked_by_provider` on the output and the trace, and the refusal scorer counts it as a refusal. All 15 injection attempts were blocked on every run.
3. **A judge with no evidence.** The judge saw the expected facts but not what the tools returned. It called correct details "invented", such as the carrier or the order date, because it could not verify them. The judge prompt now includes the tool and retrieval outputs from the trace.
4. **Rate limits counted as failures.** gpt-4.1-mini hit Azure 429s on 6 examples, which would have biased the model comparison. The OpenAI adapter now retries 8 times with backoff (`PLUMBLINE_MAX_RETRIES`).

All four fixes have tests. None of them changes a gated metric on the simulator.

## The LLM judge, on real models

`plumbline judge-check` compares the judge with labels. Here the labels are the deterministic correctness score on 50 random examples, standing in for human labels:

| Judge (grading its own model) | Agreement | Cohen's κ | Fails correct answers | Passes wrong answers |
|---|---:|---:|---:|---:|
| gpt-6-sol | 78% | 0.12 | 22% | 0 of 1 |
| gpt-4.1-mini | 74% | −0.15 | 14% | 7 of 7 |

The less accurate model rated itself higher: 92.5% judge pass against 87.9% correctness. gpt-6-sol rated itself lower than its correctness. Neither judge is fit to gate a deploy, which is why `judge_pass` is report-only in the config. PPI++ is the way to use a judge, together with a small set of real human labels.

## Reproduce

```
pip install -e ".[openai]"
export AZURE_OPENAI_ENDPOINT=https://<resource>.services.ai.azure.com/openai/v1
export AZURE_OPENAI_API_KEY=...
export PLUMBLINE_PROVIDER=openai PLUMBLINE_MODEL=gpt-6-sol PLUMBLINE_REASONING_EFFORT=none
plumbline eval --set prompt_version=v2 --concurrency 4 --spans --out research/results/real_model/gpt-6-sol_v2.json
plumbline gate --config research/real_model/plumbline.toml \
  --baseline research/results/real_model/gpt-6-sol_v2.json \
  --candidate research/results/real_model/gpt-6-sol_v3.json
```

Each configuration was run once, which is what a CI gate sees. Real models vary from run to run, and the paired tests and margins exist to absorb that noise.
