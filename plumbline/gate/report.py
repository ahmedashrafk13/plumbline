"""Markdown rendering of a gate report, sized for a pull-request comment."""
from __future__ import annotations

from .gate import GateReport, MetricVerdict

ICON = {"pass": "PASS", "improved": "IMPROVED", "warn": "WARN", "fail": "FAIL",
        "accepted": "ACCEPTED"}
HEADLINE = {
    "pass": "No regression detected: safe to merge.",
    "warn": "Inconclusive: some metrics look worse but the evidence is not significant.",
    "fail": "Blocked: a statistically significant regression was detected.",
}


def _val(metric: str, x: float) -> str:
    if metric == "cost_usd":
        return f"${x:.5f}"
    if metric.endswith("_ms"):
        return f"{x:,.0f} ms"
    if metric == "total_tokens" or metric == "llm_calls":
        return f"{x:,.1f}"
    return f"{x * 100:.1f}%"


def _delta(metric: str, v: MetricVerdict) -> str:
    if metric == "cost_usd":
        f = lambda x: f"{x:+.5f}"
    elif metric.endswith("_ms") or metric in ("total_tokens", "llm_calls"):
        f = lambda x: f"{x:+,.0f}"
    else:
        f = lambda x: f"{x * 100:+.1f}"
    return f"{f(v.delta)} [{f(v.ci_low)}, {f(v.ci_high)}]"


def render_markdown(report: GateReport, title: str = "Plumbline eval gate") -> str:
    lines = [f"## {title}: {ICON[report.status]}", "", HEADLINE[report.status], ""]
    b, c = report.baseline, report.candidate
    def label(r: dict) -> str:  # a git sha is shortened; a human run name is kept whole
        return r["git_sha"][:10] if r.get("git_sha") else r["name"]

    lines.append(f"Baseline `{label(b)}` vs candidate `{label(c)}` on **{report.n_paired}** paired "
                 f"examples (dataset `{c['dataset'].get('name')}` @ `{c['dataset'].get('version')}`)"
                 f". Mode `{report.mode}`, family-wise alpha {report.alpha:g} (Holm).")
    lines += ["", "| Metric | Baseline | Candidate | Delta [95% CI] | p (Holm) | Verdict |",
              "|---|---:|---:|---:|---:|---|"]
    for v in report.verdicts:
        arrow = "higher is better" if v.direction == "higher" else "lower is better"
        gated = "" if v.gated else " (report only)"
        lines.append(f"| `{v.metric}` <sub>{arrow}{gated}</sub> | {_val(v.metric, v.baseline_mean)} "
                     f"| {_val(v.metric, v.candidate_mean)} | {_delta(v.metric, v)} | "
                     f"{'–' if v.status == 'improved' else format(v.p_adjusted, '.3g')} | **{ICON[v.status]}** {v.reason} |")
    worst = [s for s in report.slices if s["delta"] < -0.0001][:5]
    if worst:
        lines += ["", "<details><summary>Where it got worse (by tag)</summary>", "",
                  "| Tag | n | Baseline | Candidate | Delta |", "|---|---:|---:|---:|---:|"]
        for s in worst:
            lines.append(f"| `{s['tag']}` | {s['n']} | {s['baseline'] * 100:.1f}% | "
                         f"{s['candidate'] * 100:.1f}% | {s['delta'] * 100:+.1f} |")
        lines += ["", "</details>"]
    if report.flipped:
        lines += ["", f"<details><summary>{len(report.flipped)} examples that passed before and "
                  "fail now</summary>", "", "| Example | Candidate output | Trace |",
                  "|---|---|---|"]
        for f in report.flipped:
            out = f["candidate_output"].replace("|", "\\|")
            lines.append(f"| `{f['example_id']}` | {out} | `{(f['candidate_trace'] or '')[:12]}` |")
        lines += ["", "</details>"]
    if report.notes:
        lines += ["", "**Notes**", ""] + [f"- {n}" for n in report.notes]
    lines += ["", "<sub>Paired tests: exact McNemar for pass/fail metrics, sign-flip permutation "
              "otherwise; BCa bootstrap CIs. A metric fails only when the harm is both significant "
              "and larger than its margin.</sub>"]
    return "\n".join(lines) + "\n"
