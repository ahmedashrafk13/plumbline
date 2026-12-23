"""Regression gate: compare a candidate eval run with the baseline run on the
same golden examples and decide whether the change may ship.

Decision rule for each gated metric (direction-aware):

* FAIL   the harm is statistically significant after Holm correction across all
         gated metrics (one-sided, family-wise error <= alpha) AND larger than the
         metric's practical margin; or an absolute floor/ceiling is violated.
* WARN   the point estimate is worse than the margin but the evidence is not
         significant: the eval set is too small to tell. The report says how many
         examples would be needed.
* PASS   otherwise (IMPROVED when a significant improvement is detected).

In ``mode="noninferiority"`` the burden flips: a metric passes only when the
data show it is not worse than the margin (stricter, needs larger eval sets).
"""
from __future__ import annotations

import math
from dataclasses import asdict, dataclass, field
from typing import Any

import numpy as np

from ..evals.runner import EvalRun
from ..stats.paired import compare_paired, holm, paired_sample_size, sign_flip_pvalue, mcnemar_exact


@dataclass
class MetricRule:
    name: str
    direction: str = "higher"       # "higher" or "lower" is better
    margin: float | None = None      # absolute practical margin
    margin_rel: float | None = None  # margin as a fraction of the baseline mean
    floor: float | None = None       # candidate mean must be >= floor
    ceiling: float | None = None     # candidate mean must be <= ceiling
    gate: bool = True                # False = report only

    @property
    def higher_is_better(self) -> bool:
        if self.direction not in ("higher", "lower"):
            raise ValueError(f"direction must be 'higher' or 'lower', got {self.direction!r}")
        return self.direction == "higher"

    def effective_margin(self, baseline_mean: float) -> float:
        if self.margin is not None:
            return float(self.margin)
        if self.margin_rel is not None:
            return float(self.margin_rel) * abs(baseline_mean)
        return 0.0


@dataclass
class MetricVerdict:
    metric: str
    status: str
    direction: str
    n: int
    baseline_mean: float
    candidate_mean: float
    delta: float
    ci_low: float
    ci_high: float
    p_value: float
    p_adjusted: float
    margin: float
    test: str
    reason: str
    gated: bool
    needed_n: int | None = None


@dataclass
class GateReport:
    status: str
    alpha: float
    mode: str
    baseline: dict[str, Any]
    candidate: dict[str, Any]
    n_paired: int
    verdicts: list[MetricVerdict]
    notes: list[str] = field(default_factory=list)
    slices: list[dict[str, Any]] = field(default_factory=list)
    flipped: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        d["verdicts"] = [asdict(v) for v in self.verdicts]
        return d

    @property
    def passed(self) -> bool:
        return self.status != "fail"


def _run_info(run: EvalRun) -> dict[str, Any]:
    return {"id": run.id, "name": run.name, "dataset": run.dataset,
            "git_sha": run.metadata.get("git_sha"), "metadata": run.metadata}


def evaluate_gate(baseline: EvalRun, candidate: EvalRun, rules: list[MetricRule], *,
                  alpha: float = 0.05, mode: str = "regression", n_boot: int = 10_000,
                  seed: int = 0, accept: list[str] | None = None) -> GateReport:
    """``accept`` lists metrics a reviewer has explicitly accepted a regression
    on (e.g. a deliberate cost increase for a quality win). They are still
    measured and shown, but do not block, and the override is recorded."""
    if mode not in ("regression", "noninferiority"):
        raise ValueError(mode)
    notes: list[str] = []
    accept = set(accept or [])
    unknown = accept - {r.name for r in rules}
    if unknown:
        raise ValueError(f"--accept names unknown metrics: {sorted(unknown)}")
    if accept:
        from dataclasses import replace
        rules = [replace(r, gate=False) if r.name in accept else r for r in rules]
        notes.append(f"Reviewer accepted regressions on: {', '.join(sorted(accept))} "
                     "(reported, not gated).")
    if baseline.dataset.get("version") != candidate.dataset.get("version"):
        notes.append(f"Dataset changed: baseline {baseline.dataset.get('version')} vs candidate "
                     f"{candidate.dataset.get('version')}. Only shared examples are compared; "
                     "refresh the baseline after editing the golden set.")

    raw: list[tuple[MetricRule, Any, float]] = []
    n_paired = 0
    for rule in rules:
        b, c = baseline.per_example(rule.name), candidate.per_example(rule.name)
        ids = sorted(b.keys() & c.keys())
        if not ids:
            notes.append(f"Metric '{rule.name}' missing from one of the runs; skipped.")
            continue
        n_paired = max(n_paired, len(ids))
        bv = np.array([b[i] for i in ids])
        cv = np.array([c[i] for i in ids])
        margin = rule.effective_margin(float(bv.mean()))
        res = compare_paired(rule.name, bv, cv, higher_is_better=rule.higher_is_better,
                             alpha=alpha, margin=margin if mode == "noninferiority" else 0.0,
                             mode=mode, n_boot=n_boot, seed=seed)
        raw.append((rule, res, margin))
        missing = len(b.keys() ^ c.keys())
        if missing:
            notes.append(f"'{rule.name}': {missing} examples present in only one run were ignored.")

    gated_idx = [i for i, (r, _, _) in enumerate(raw) if r.gate]
    adj_gated = holm([raw[i][1].p_value for i in gated_idx]) if gated_idx else []
    adjusted = {i: p for i, p in zip(gated_idx, adj_gated)}

    verdicts: list[MetricVerdict] = []
    for i, (rule, res, margin) in enumerate(raw):
        hib = rule.higher_is_better
        harm = -res.delta if hib else res.delta  # positive = worse
        p_adj = adjusted.get(i, res.p_value)
        status, reason, needed = "pass", "", None
        if mode == "regression":
            significant = p_adj < alpha
            if significant and harm > margin:
                status = "fail"
                reason = (f"significant regression of {_fmt(harm, rule.name)} "
                          f"(margin {_fmt(margin, rule.name)}, Holm p={p_adj:.3g})")
            elif harm > margin:
                status = "warn"
                sd = _sd_diff(baseline, candidate, rule.name)
                target = max(margin, 1e-12) if margin > 0 else max(harm, 1e-12)
                needed = paired_sample_size(sd, target, alpha=alpha, power=0.8)
                reason = (f"worse by {_fmt(harm, rule.name)} but not significant "
                          f"(Holm p={p_adj:.3g}); ~{needed} examples needed to resolve")
            else:
                # report significant improvements (display only, no multiplicity claim)
                better = _improvement_p(baseline, candidate, rule)
                if better < alpha and harm < 0:
                    status = "improved"
                    reason = f"significant improvement of {_fmt(-harm, rule.name)} (p={better:.3g})"
                else:
                    reason = "no meaningful regression detected"
        else:  # non-inferiority: small p means "shown not worse than margin"
            if p_adj < alpha:
                reason = f"non-inferior within {_fmt(margin, rule.name)} (Holm p={p_adj:.3g})"
            else:
                status = "fail"
                reason = (f"could not show non-inferiority within {_fmt(margin, rule.name)} "
                          f"(Holm p={p_adj:.3g})")
        if rule.floor is not None and res.candidate_mean < rule.floor:
            status = "fail"
            reason = f"below floor {rule.floor:g} (candidate {res.candidate_mean:.4g}); " + reason
        if rule.ceiling is not None and res.candidate_mean > rule.ceiling:
            status = "fail"
            reason = f"above ceiling {rule.ceiling:g} (candidate {res.candidate_mean:.4g}); " + reason
        if not rule.gate and status in ("fail", "warn"):
            tag = "[accepted] " if rule.name in accept else "[report-only] "
            status = "accepted" if rule.name in accept else "warn"
            reason = tag + reason
        verdicts.append(MetricVerdict(
            metric=rule.name, status=status, direction=rule.direction, n=res.n,
            baseline_mean=res.baseline_mean, candidate_mean=res.candidate_mean, delta=res.delta,
            ci_low=res.ci_low, ci_high=res.ci_high, p_value=res.p_value, p_adjusted=p_adj,
            margin=margin, test=res.test, reason=reason, gated=rule.gate, needed_n=needed))

    statuses = {v.status for v in verdicts}
    overall = "fail" if "fail" in statuses else "warn" if "warn" in statuses else "pass"
    if not verdicts:
        overall = "fail"
        notes.append("No gated metric could be compared; failing closed.")
    report = GateReport(status=overall, alpha=alpha, mode=mode, baseline=_run_info(baseline),
                        candidate=_run_info(candidate), n_paired=n_paired, verdicts=verdicts,
                        notes=notes)
    primary = next((r for r in rules if r.gate and r.higher_is_better), None)
    if primary is not None:
        report.slices = slice_deltas(baseline, candidate, primary.name)
        report.flipped = flipped_examples(baseline, candidate, primary.name)
    return report


def _improvement_p(baseline: EvalRun, candidate: EvalRun, rule: MetricRule) -> float:
    b, c = baseline.per_example(rule.name), candidate.per_example(rule.name)
    ids = sorted(b.keys() & c.keys())
    bv, cv = np.array([b[i] for i in ids]), np.array([c[i] for i in ids])
    good = "greater" if rule.higher_is_better else "less"
    if np.all(np.isin(bv, (0, 1))) and np.all(np.isin(cv, (0, 1))):
        return mcnemar_exact(bv, cv, alternative=good)["p_value"]
    return sign_flip_pvalue(cv - bv, alternative=good)


def _sd_diff(baseline: EvalRun, candidate: EvalRun, metric: str) -> float:
    b, c = baseline.per_example(metric), candidate.per_example(metric)
    ids = sorted(b.keys() & c.keys())
    d = np.array([c[i] - b[i] for i in ids])
    return float(d.std(ddof=1)) if d.size > 1 else 0.0


def _fmt(x: float, metric: str) -> str:
    if metric == "cost_usd":
        return f"${x:.6f}"
    if metric.endswith("_ms"):
        return f"{x:.0f} ms"
    if metric == "total_tokens":
        return f"{x:.0f} tokens"
    return f"{x * 100:.1f} pts"


def slice_deltas(baseline: EvalRun, candidate: EvalRun, metric: str) -> list[dict[str, Any]]:
    """Per-tag deltas, worst first: where did the regression come from?"""
    b, c = baseline.per_example(metric), candidate.per_example(metric)
    tags: dict[str, set[str]] = {}
    for r in candidate.results:
        for t in r.get("tags") or []:
            tags.setdefault(t, set()).add(r["example_id"])
    out = []
    for t, ids in tags.items():
        ids = sorted(ids & b.keys() & c.keys())
        if not ids:
            continue
        bv = float(np.mean([b[i] for i in ids]))
        cv = float(np.mean([c[i] for i in ids]))
        out.append({"tag": t, "n": len(ids), "baseline": bv, "candidate": cv, "delta": cv - bv})
    return sorted(out, key=lambda s: s["delta"])


def flipped_examples(baseline: EvalRun, candidate: EvalRun, metric: str,
                     limit: int = 10) -> list[dict[str, Any]]:
    """Examples that passed on the baseline and fail on the candidate."""
    b, c = baseline.per_example(metric), candidate.per_example(metric)
    outputs = {r["example_id"]: r for r in candidate.results if r["repeat"] == 0}
    base_out = {r["example_id"]: r for r in baseline.results if r["repeat"] == 0}
    flips = [i for i in sorted(b.keys() & c.keys()) if b[i] - c[i] >= 0.5]
    out = []
    for i in flips[:limit]:
        out.append({"example_id": i, "baseline_score": b[i], "candidate_score": c[i],
                    "candidate_trace": outputs.get(i, {}).get("trace_id"),
                    "baseline_output": _short(base_out.get(i, {}).get("output")),
                    "candidate_output": _short(outputs.get(i, {}).get("output"))})
    return out


def _short(o: Any, n: int = 160) -> str:
    from ..evals.scorers import answer_text

    if o is None:
        return ""
    s = answer_text(o).replace("\n", " ")
    return s if len(s) <= n else s[:n - 1] + "…"


def finite(x: float) -> bool:
    return x is not None and not math.isnan(x) and not math.isinf(x)
