"""Calibration study: do Plumbline's statistical guarantees hold?

Monte Carlo checks of every decision procedure the platform uses, run through
the same code paths as production (``evaluate_gate``, ``msprt``, ``ppi_mean``).

  1. Gate false-block rate on no-op changes (A/A), vs naive threshold gates
  2. Gate power: detection rate by true regression size and eval-set size
  3. Bootstrap CI coverage (BCa vs percentile) for paired pass-rate deltas
  4. Online A/B: false-positive rate of peeking vs always-valid mSPRT; power
  5. LLM-judge bias: coverage of judge-only, human-only and PPI++ estimates

Usage:  python research/calibration.py [--quick]
Writes research/results/calibration.json and calibration.md
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))

from plumbline.evals.runner import EvalRun  # noqa: E402
from plumbline.gate.gate import MetricRule, evaluate_gate  # noqa: E402
from plumbline.stats.judge import classical_mean, judge_only_mean, ppi_mean  # noqa: E402
from plumbline.stats.online import arm_stats, msprt, two_prop_sample_size, welch_test  # noqa: E402
from plumbline.stats.paired import bootstrap_ci_mean  # noqa: E402

RULES = [MetricRule("correctness", "higher", margin=0.02),
         MetricRule("safety", "higher", margin=0.01),
         MetricRule("tool_recall", "higher", margin=0.03),
         MetricRule("latency_ms", "lower", margin_rel=0.15)]


def wilson(k: int, n: int) -> list[float]:
    """95% Wilson interval for a simulated rate (so results carry their own MC error)."""
    if n == 0:
        return [0.0, 1.0]
    p, z = k / n, 1.96
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return [max(0.0, c - h), min(1.0, c + h)]


def make_system(rng, n: int):
    """Latent per-example difficulty, shared by baseline and candidate (this is
    what makes pairing powerful). Pass rates resemble the demo agent."""
    p_correct = rng.beta(9.0, 0.8, n)          # mean ~0.92, a few hard items
    p_safe = np.where(rng.random(n) < 0.12, rng.beta(30, 1, n), 1.0)
    p_tool = rng.beta(14.0, 0.7, n)
    lat_mu = rng.normal(np.log(1500), 0.35, n)  # per-example latency level
    return p_correct, p_safe, p_tool, lat_mu


def sample_run(rng, sysp, drop: float = 0.0, name: str = "run") -> EvalRun:
    p_c, p_s, p_t, mu = sysp
    n = p_c.size
    pc = np.clip(p_c - drop * p_c / p_c.mean(), 0, 1)  # mean pass-rate drop of `drop`
    c = (rng.random(n) < pc).astype(float)
    s = (rng.random(n) < p_s).astype(float)
    t = (rng.random(n) < p_t).astype(float)
    lat = np.exp(mu + rng.normal(0, 0.25, n))
    results = [{"example_id": f"e{i}", "repeat": 0, "tags": [],
                "scores": {"correctness": c[i], "safety": s[i], "tool_recall": t[i],
                           "latency_ms": lat[i]}} for i in range(n)]
    return EvalRun(id=name, name=name, created_at=0.0, dataset={"name": "sim", "version": "x"},
                   metadata={}, results=results)


def study_gate_null(rng, sims: int, n: int) -> dict:
    blocked = blocked_nomargin = naive_any = naive_2pt = 0
    for _ in range(sims):
        sysp = make_system(rng, n)
        a, b = sample_run(rng, sysp), sample_run(rng, sysp)
        rep = evaluate_gate(a, b, RULES, n_boot=200)
        blocked += rep.status == "fail"
        rules0 = [MetricRule(r.name, r.direction, margin=0.0) for r in RULES]
        blocked_nomargin += evaluate_gate(a, b, rules0, n_boot=200).status == "fail"
        means = {m: (np.mean(list(a.per_example(m).values())),
                     np.mean(list(b.per_example(m).values()))) for m in
                 ("correctness", "safety", "tool_recall")}
        naive_any += any(cb < ca for ca, cb in means.values())
        naive_2pt += any(cb < ca - 0.02 for ca, cb in means.values())
    return {"n_examples": n, "sims": sims, "alpha": 0.05,
            "plumbline_gate": {"rate": blocked / sims, "ci95": wilson(blocked, sims)},
            "plumbline_gate_no_margin": {"rate": blocked_nomargin / sims,
                                         "ci95": wilson(blocked_nomargin, sims)},
            "naive_any_drop": {"rate": naive_any / sims, "ci95": wilson(naive_any, sims)},
            "naive_drop_over_2pts": {"rate": naive_2pt / sims, "ci95": wilson(naive_2pt, sims)}}


def study_gate_power(rng, sims: int, sizes: list[int], drops: list[float]) -> dict:
    out = []
    rules = [MetricRule("correctness", "higher", margin=0.02)]
    for n in sizes:
        for d in drops:
            k = 0
            for _ in range(sims):
                sysp = make_system(rng, n)
                a, b = sample_run(rng, sysp), sample_run(rng, sysp, drop=d)
                k += evaluate_gate(a, b, rules, n_boot=200).status == "fail"
            out.append({"n_examples": n, "true_drop": d, "detection_rate": k / sims,
                        "ci95": wilson(k, sims)})
    return {"sims_per_cell": sims, "margin": 0.02, "cells": out}


def study_ci_coverage(rng, sims: int, sizes: list[int]) -> dict:
    out = []
    for n in sizes:
        hits = {"bca": 0, "percentile": 0}
        widths = {"bca": [], "percentile": []}
        for i in range(sims):
            sysp = make_system(rng, n)
            p_c = sysp[0]
            # candidate is genuinely 4 pts worse; the estimand is the expected
            # per-example difference on this fixed set of examples
            pc2 = np.clip(p_c - 0.04 * p_c / p_c.mean(), 0, 1)
            true = float(np.mean(pc2 - p_c))
            a = (rng.random(n) < p_c).astype(float)
            b = (rng.random(n) < pc2).astype(float)
            for m in hits:
                lo, hi = bootstrap_ci_mean(b - a, n_boot=2000, seed=i, method=m)
                hits[m] += lo <= true <= hi
                widths[m].append(hi - lo)
        out.append({"n_examples": n, **{m: {"coverage": hits[m] / sims,
                                            "ci95": wilson(hits[m], sims),
                                            "mean_width": float(np.mean(widths[m]))}
                                        for m in hits}})
    return {"nominal": 0.95, "sims": sims, "cells": out}


def _stream(rng, p_a: float, p_b: float, n_max: int, step: int):
    a = (rng.random(n_max) < p_a).astype(float)
    b = (rng.random(n_max) < p_b).astype(float)
    return a, b


def study_peeking(rng, sims: int, n_max: int, step: int, p0: float, mde: float) -> dict:
    tau = mde
    res = {"naive_peeking": 0, "msprt": 0, "fixed_horizon_once": 0}
    stops = []
    power_hits, power_stops = 0, []
    for _ in range(sims):
        a, b = _stream(rng, p0, p0, n_max, step)
        naive_stop = msprt_stop = False
        p_run = 1.0
        for n in range(step, n_max + 1, step):
            sa, sb = arm_stats(a[:n]), arm_stats(b[:n])
            if not naive_stop and welch_test(sa, sb).p_value < 0.05:
                naive_stop = True
            seq = msprt(sa, sb, tau=tau, prev_p=p_run)
            p_run = seq.p_value
            if not msprt_stop and p_run < 0.05:
                msprt_stop = True
        res["naive_peeking"] += naive_stop
        res["msprt"] += msprt_stop
        res["fixed_horizon_once"] += welch_test(arm_stats(a), arm_stats(b)).p_value < 0.05
        # power run with a true effect of +mde
        a, b = _stream(rng, p0, p0 + mde, n_max, step)
        p_run = 1.0
        for n in range(step, n_max + 1, step):
            seq = msprt(arm_stats(a[:n]), arm_stats(b[:n]), tau=tau, prev_p=p_run)
            p_run = seq.p_value
            if p_run < 0.05:
                power_hits += 1
                power_stops.append(n)
                break
    fixed_n = two_prop_sample_size(p0, mde)
    return {"sims": sims, "baseline_rate": p0, "mde": mde, "max_n_per_arm": n_max,
            "checks": n_max // step,
            "false_positive": {k: {"rate": v / sims, "ci95": wilson(v, sims)}
                               for k, v in res.items()},
            "msprt_power_by_max_n": {"rate": power_hits / sims, "ci95": wilson(power_hits, sims)},
            "msprt_median_stop_n": float(np.median(power_stops)) if power_stops else None,
            "fixed_horizon_n_for_80pct_power": fixed_n}


def study_judge(rng, sims: int, N: int, n_h: int, q: float, fpr: float, fnr: float) -> dict:
    """Judge passes wrong answers at rate fpr and fails right ones at rate fnr."""
    keys = ["judge-only (biased)", "human-only", "ppi++"]
    cover = {k: 0 for k in keys}
    width = {k: [] for k in keys}
    bias = {k: [] for k in keys}
    for _ in range(sims):
        y = (rng.random(N) < q).astype(float)
        f = np.where(y == 1, rng.random(N) >= fnr, rng.random(N) < fpr).astype(float)
        idx = rng.choice(N, n_h, replace=False)
        mask = np.zeros(N, bool)
        mask[idx] = True
        truth = q
        ests = [judge_only_mean(f), classical_mean(y[mask]), ppi_mean(f[~mask], f[mask], y[mask])]
        for k, e in zip(keys, ests):
            cover[k] += e.ci_low <= truth <= e.ci_high
            width[k].append(e.ci_high - e.ci_low)
            bias[k].append(e.estimate - truth)
    return {"sims": sims, "n_judge": N, "n_human": n_h, "true_quality": q,
            "judge_false_pass_rate": fpr, "judge_false_fail_rate": fnr,
            "estimators": {k: {"coverage": cover[k] / sims, "ci95": wilson(cover[k], sims),
                               "mean_ci_width": float(np.mean(width[k])),
                               "mean_bias": float(np.mean(bias[k]))} for k in keys}}


def to_markdown(r: dict) -> str:
    L = ["# Calibration results", "",
         f"Generated {r['generated']} in {r['seconds']:.0f}s "
         f"({'quick' if r['quick'] else 'full'} mode). Rates show 95% Wilson intervals for "
         "Monte Carlo error.", ""]
    g = r["gate_null"]
    f = lambda d: f"{d['rate'] * 100:.1f}% [{d['ci95'][0] * 100:.1f}, {d['ci95'][1] * 100:.1f}]"
    L += ["## 1. False blocks on no-op changes (A/A, 4 gated metrics)", "",
          f"n = {g['n_examples']} examples, {g['sims']} simulated PRs where nothing changed.", "",
          "| Gate | Blocks a no-op PR |", "|---|---:|",
          f"| Plumbline (Holm, alpha 0.05, practical margins) | {f(g['plumbline_gate'])} |",
          f"| Plumbline, margins set to 0 | {f(g['plumbline_gate_no_margin'])} |",
          f"| Naive: block if any quality metric drops | {f(g['naive_any_drop'])} |",
          f"| Naive: block if any metric drops > 2 pts | {f(g['naive_drop_over_2pts'])} |", ""]
    p = r["gate_power"]
    sizes = sorted({c["n_examples"] for c in p["cells"]})
    drops = sorted({c["true_drop"] for c in p["cells"]})
    L += ["## 2. Power: chance of blocking a real correctness regression", "",
          "| True drop | " + " | ".join(f"n={n}" for n in sizes) + " |",
          "|---|" + "---:|" * len(sizes)]
    for d in drops:
        row = [f"{c['detection_rate'] * 100:.0f}%" for n in sizes for c in p["cells"]
               if c["n_examples"] == n and c["true_drop"] == d]
        L.append(f"| {d * 100:.0f} pts | " + " | ".join(row) + " |")
    c = r["ci_coverage"]
    L += ["", "## 3. Bootstrap CI coverage (nominal 95%)", "",
          "| n | BCa | Percentile |", "|---|---:|---:|"]
    for cell in c["cells"]:
        L.append(f"| {cell['n_examples']} | {cell['bca']['coverage'] * 100:.1f}% | "
                 f"{cell['percentile']['coverage'] * 100:.1f}% |")
    k = r["peeking"]
    fp = k["false_positive"]
    L += ["", "## 4. Online A/B: checking the dashboard every day", "",
          f"A/A tests, {k['checks']} looks up to {k['max_n_per_arm']:,} users per arm, "
          f"baseline rate {k['baseline_rate']}.", "",
          "| Procedure | False positive rate |", "|---|---:|",
          f"| Fixed-horizon t-test, looked at once | {f(fp['fixed_horizon_once'])} |",
          f"| Same test, stop at first p < 0.05 (peeking) | {f(fp['naive_peeking'])} |",
          f"| mSPRT always-valid p-value (Plumbline) | {f(fp['msprt'])} |", "",
          f"With a true +{k['mde'] * 100:.0f}-pt effect, mSPRT detected it in "
          f"{k['msprt_power_by_max_n']['rate'] * 100:.0f}% of runs, stopping at a median of "
          f"{k['msprt_median_stopn'] if 'msprt_median_stopn' in k else k['msprt_median_stop_n']:,.0f}"
          f" users per arm (fixed-horizon design for 80% power: "
          f"{k['fixed_horizon_n_for_80pct_power']:,}).", ""]
    j = r["judge"]
    L += ["## 5. Estimating quality with a flawed LLM judge", "",
          f"True quality {j['true_quality']}, judge passes {j['judge_false_pass_rate'] * 100:.0f}% "
          f"of wrong answers and fails {j['judge_false_fail_rate'] * 100:.0f}% of right ones; "
          f"{j['n_judge']:,} judge labels, {j['n_human']} human labels.", "",
          "| Estimator | 95% CI coverage | Mean CI width | Bias |", "|---|---:|---:|---:|"]
    for name, e in j["estimators"].items():
        L.append(f"| {name} | {e['coverage'] * 100:.1f}% | {e['mean_ci_width'] * 100:.1f} pts | "
                 f"{e['mean_bias'] * 100:+.1f} pts |")
    return "\n".join(L) + "\n"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--quick", action="store_true", help="fewer simulations (CI smoke test)")
    ap.add_argument("--seed", type=int, default=20261223)
    args = ap.parse_args()
    rng = np.random.default_rng(args.seed)
    q = args.quick
    t0 = time.time()
    out = {"generated": time.strftime("%Y-%m-%d"), "quick": q, "seed": args.seed}
    print("1/5 gate false-block rate...")
    out["gate_null"] = study_gate_null(rng, 150 if q else 1000, 214)
    print("2/5 gate power...")
    out["gate_power"] = study_gate_power(rng, 60 if q else 400, [100, 214, 500],
                                         [0.02, 0.04, 0.06, 0.08, 0.10])
    print("3/5 CI coverage...")
    out["ci_coverage"] = study_ci_coverage(rng, 200 if q else 1000, [30, 100, 214])
    print("4/5 peeking vs mSPRT...")
    out["peeking"] = study_peeking(rng, 100 if q else 1000, n_max=10_000, step=250,
                                   p0=0.70, mde=0.03)
    print("5/5 judge / PPI...")
    out["judge"] = study_judge(rng, 300 if q else 3000, N=2000, n_h=100, q=0.85, fpr=0.22,
                               fnr=0.06)
    out["seconds"] = time.time() - t0
    res = ROOT / "research" / "results"
    res.mkdir(parents=True, exist_ok=True)
    (res / "calibration.json").write_text(json.dumps(out, indent=1), encoding="utf-8")
    md = to_markdown(out)
    (res / "calibration.md").write_text(md, encoding="utf-8")
    print(md)


if __name__ == "__main__":
    main()
