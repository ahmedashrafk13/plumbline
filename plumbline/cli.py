"""plumbline command line.

  plumbline eval      run the golden dataset against the target, save the run
  plumbline gate      compare a candidate run to the baseline; exit 1 on regression
  plumbline judge-check   how far to trust the LLM judge (agreement + PPI estimate)
  plumbline power     how many examples / users a test needs
  plumbline serve     start the API + dashboard server
  plumbline seed-demo fill a server database with a realistic demo workload
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path
from typing import Any


def _parse_sets(pairs: list[str] | None) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for p in pairs or []:
        if "=" not in p:
            raise SystemExit(f"--set expects key=value, got {p!r}")
        k, v = p.split("=", 1)
        try:
            out[k] = json.loads(v)
        except json.JSONDecodeError:
            out[k] = v
    return out


def _run(cfg, sets: dict[str, Any], name: str, judge: bool = True,
         concurrency: int | None = None):
    from .evals import Dataset, run_eval
    from .gate import build_scorers, build_target

    ds = Dataset.load(cfg.path(cfg.dataset))
    target = build_target(cfg, sets)
    scorers = build_scorers(cfg, {} if judge else {"judge": False})
    meta = {"params": {**cfg.params, **sets}, "config": cfg.root.name}  # no absolute local path
    return run_eval(target, ds, scorers, name=name, repeats=cfg.repeats,
                    concurrency=concurrency or cfg.concurrency, metadata=meta)


def _configure_tracing(args, cfg) -> None:
    endpoint = getattr(args, "endpoint", None) or os.environ.get("PLUMBLINE_ENDPOINT")
    if endpoint:
        from .sdk import configure
        configure(project=cfg.project, endpoint=endpoint)


def _print_summary(run) -> None:
    s = run.summary()
    width = max(len(k) for k in s) if s else 10
    print(f"run {run.id} '{run.name}' on {run.dataset['name']}@{run.dataset['version']} "
          f"(n={run.dataset['n']})")
    for k, v in s.items():
        mean = v["mean"]
        shown = f"{mean:.5f}" if k == "cost_usd" else f"{mean:,.1f}" if k.endswith(
            ("_ms", "tokens")) else f"{mean:.4f}"
        print(f"  {k:<{width}}  {shown}")


def _upload(run, endpoint: str) -> None:
    import httpx

    headers = {}
    if os.environ.get("PLUMBLINE_API_KEY"):
        headers["authorization"] = f"Bearer {os.environ['PLUMBLINE_API_KEY']}"
    r = httpx.post(endpoint.rstrip("/") + "/v1/runs", json=run.to_dict(), headers=headers,
                   timeout=30)
    r.raise_for_status()
    print(f"uploaded run {run.id} to {endpoint}")


def cmd_eval(args) -> int:
    from .gate import load_config

    cfg = load_config(args.config)
    _configure_tracing(args, cfg)
    run = _run(cfg, _parse_sets(args.set), args.name or "eval", judge=not args.no_judge,
               concurrency=args.concurrency)
    _print_summary(run)
    if args.out:
        path = run.save(args.out, include_spans=args.spans)
        print(f"saved {path}")
    if args.endpoint:
        from .sdk import get_tracer
        get_tracer().flush()
        _upload(run, args.endpoint)
    return 0


def cmd_gate(args) -> int:
    from .evals import EvalRun
    from .gate import evaluate_gate, load_config, render_markdown

    cfg = load_config(args.config)
    baseline_path = Path(args.baseline) if args.baseline else cfg.path(cfg.baseline)
    if not baseline_path.exists():
        print(f"baseline {baseline_path} not found. Create it on the main branch with "
              f"`plumbline eval --out {baseline_path}`.", file=sys.stderr)
        return 2
    baseline = EvalRun.load(baseline_path)
    if args.candidate:
        candidate = EvalRun.load(args.candidate)
    else:
        _configure_tracing(args, cfg)
        candidate = _run(cfg, _parse_sets(args.set), args.name or "candidate",
                         concurrency=args.concurrency)
        if args.save_candidate:
            candidate.save(args.save_candidate)
    accept = [m.strip() for m in (args.accept or "").split(",") if m.strip()]
    report = evaluate_gate(baseline, candidate, cfg.metrics, alpha=cfg.alpha, mode=cfg.mode,
                           accept=accept)
    md = render_markdown(report)
    print(md)
    if args.report:
        Path(args.report).write_text(md, encoding="utf-8")
    if args.json:
        Path(args.json).write_text(json.dumps(report.to_dict(), indent=1, default=str),
                                   encoding="utf-8")
    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as f:
            f.write(md)
    if args.endpoint:
        import httpx
        httpx.post(args.endpoint.rstrip("/") + "/v1/gates",
                   json={"report": report.to_dict(), "markdown": md}, timeout=30)
    if report.status == "fail":
        return 1
    if report.status == "warn" and args.strict:
        return 1
    return 0


def cmd_judge_check(args) -> int:
    import numpy as np

    from .evals import EvalRun
    from .stats import agreement_report, classical_mean, judge_only_mean, ppi_mean

    run = EvalRun.load(args.run)
    judge = run.per_example(args.judge_metric)
    if args.labels:
        labels = {}
        for line in Path(args.labels).read_text(encoding="utf-8").splitlines():
            if line.strip():
                d = json.loads(line)
                labels[str(d["example_id"])] = float(d["label"])
    else:  # demo: the programmatic gold metric stands in for human labels
        gold = run.per_example(args.gold_metric)
        rng = np.random.default_rng(args.seed)
        ids = sorted(gold)
        pick = rng.choice(len(ids), size=min(args.n_labels, len(ids)), replace=False)
        labels = {ids[i]: gold[ids[i]] for i in pick}
        print(f"(no --labels given: using '{args.gold_metric}' on {len(labels)} random "
              "examples as stand-in human labels)")
    lab = sorted(set(labels) & set(judge))
    unl = sorted(set(judge) - set(labels))
    f_l = np.array([judge[i] for i in lab])
    y = np.array([labels[i] for i in lab])
    f_u = np.array([judge[i] for i in unl])
    rep = agreement_report(f_l, y)
    est = [judge_only_mean(np.concatenate([f_u, f_l])), classical_mean(y),
           ppi_mean(f_u, f_l, y)]
    print(json.dumps({"agreement": rep, "estimates": [e.to_dict() for e in est]}, indent=1))
    return 0


def cmd_power(args) -> int:
    from .stats import paired_sample_size, two_prop_sample_size

    if args.kind == "paired":
        p = args.p
        # sd of paired binary differences, assuming a discordance rate of 2*p*(1-p)*(1-rho)
        disc = 2 * p * (1 - p) * (1 - args.rho)
        sd = (disc - args.mde ** 2) ** 0.5 if disc > args.mde ** 2 else disc ** 0.5
        n = paired_sample_size(sd, args.mde, alpha=args.alpha, power=args.power)
        print(f"~{n} golden examples to detect a {args.mde * 100:.1f}-pt drop from {p * 100:.0f}% "
              f"(alpha {args.alpha}, power {args.power}, within-example correlation {args.rho})")
    else:
        n = two_prop_sample_size(args.p, args.mde, alpha=args.alpha, power=args.power)
        print(f"~{n:,} users per arm to detect {args.p * 100:.1f}% -> "
              f"{(args.p + args.mde) * 100:.1f}% (alpha {args.alpha}, power {args.power})")
    return 0


def cmd_serve(args) -> int:
    import uvicorn

    os.environ["PLUMBLINE_DB"] = args.db
    uvicorn.run("plumbline.server.app:create_app", factory=True, host=args.host, port=args.port,
                log_level="info")
    return 0


def cmd_seed_demo(args) -> int:
    from .demo import seed

    seed(db_url=args.db, days=args.days, sessions_per_day=args.sessions_per_day)
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(prog="plumbline", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    e = sub.add_parser("eval", help="run an eval")
    e.add_argument("--config", default="plumbline.toml")
    e.add_argument("--set", action="append", help="override a target param, key=value")
    e.add_argument("--concurrency", type=int, help="parallel examples (lower it for rate limits)")
    e.add_argument("--name")
    e.add_argument("--out", help="save the run JSON here")
    e.add_argument("--spans", action="store_true", help="include spans in the saved run")
    e.add_argument("--no-judge", action="store_true")
    e.add_argument("--endpoint", help="Plumbline server URL to send traces and the run to")
    e.set_defaults(fn=cmd_eval)

    g = sub.add_parser("gate", help="regression gate (exit 1 = blocked)")
    g.add_argument("--config", default="plumbline.toml")
    g.add_argument("--baseline")
    g.add_argument("--candidate", help="existing run JSON; omit to run the candidate now")
    g.add_argument("--save-candidate")
    g.add_argument("--set", action="append")
    g.add_argument("--concurrency", type=int, help="parallel examples (lower it for rate limits)")
    g.add_argument("--name")
    g.add_argument("--report", help="write the markdown report here")
    g.add_argument("--json", help="write the JSON report here")
    g.add_argument("--accept", help="comma-separated metrics whose regression a reviewer "
                   "accepted (e.g. from a PR label)")
    g.add_argument("--strict", action="store_true", help="treat WARN as failure")
    g.add_argument("--endpoint")
    g.set_defaults(fn=cmd_gate)

    j = sub.add_parser("judge-check", help="judge agreement and PPI estimate")
    j.add_argument("run")
    j.add_argument("--labels", help="JSONL of {example_id, label}")
    j.add_argument("--judge-metric", default="judge_pass")
    j.add_argument("--gold-metric", default="correctness")
    j.add_argument("--n-labels", type=int, default=50)
    j.add_argument("--seed", type=int, default=0)
    j.set_defaults(fn=cmd_judge_check)

    pw = sub.add_parser("power", help="sample size for gates and A/B tests")
    pw.add_argument("kind", choices=["paired", "ab"])
    pw.add_argument("--p", type=float, default=0.9, help="baseline pass rate")
    pw.add_argument("--mde", type=float, default=0.03, help="smallest change worth detecting")
    pw.add_argument("--alpha", type=float, default=0.05)
    pw.add_argument("--power", type=float, default=0.8)
    pw.add_argument("--rho", type=float, default=0.5, help="paired: within-example correlation")
    pw.set_defaults(fn=cmd_power)

    s = sub.add_parser("serve", help="run the API + dashboard")
    s.add_argument("--host", default="127.0.0.1")
    s.add_argument("--port", type=int, default=7300)
    s.add_argument("--db", default="sqlite:///plumbline.db")
    s.set_defaults(fn=cmd_serve)

    sd = sub.add_parser("seed-demo", help="fill a database with demo data")
    sd.add_argument("--db", default="sqlite:///plumbline.db")
    sd.add_argument("--days", type=int, default=14)
    sd.add_argument("--sessions-per-day", type=int, default=160)
    sd.set_defaults(fn=cmd_seed_demo)

    args = p.parse_args(argv)
    return int(args.fn(args) or 0)


if __name__ == "__main__":
    sys.exit(main())
