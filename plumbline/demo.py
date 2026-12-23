"""Seeds a database with two weeks of realistic, fully simulated activity for
the demo support agent:

  day 0-14   production traffic (traces with tool calls, latency, cost, feedback)
  day 2-6    A/B experiment v1 vs v2 (v2 wins, then rolls out)
  day 7      a 3-hour order-service outage (error spike in the dashboard)
  day 9-14   A/B experiment v2 vs v4 (PR #16 was inconclusive offline; still running)
  gates      PR #12 v1->v2 passes, PR #15 v3 is blocked, PR #16 v4 is inconclusive,
             PR #19 model downgrade is blocked

Everything goes through the same code paths as real use: the instrumented
agent, the eval runner, the gate, and the server's ingest functions.
"""
from __future__ import annotations

import random
import time
from pathlib import Path
from typing import Any

DAY_NS = 86_400 * 10**9
HOUR_NS = 3600 * 10**9


def _retime(spans: list[dict[str, Any]], start_ns: int, rng: random.Random) -> None:
    """Lay spans out on a realistic timeline: simulated LLM latency, tool
    latency of 15-140 ms, children in order inside their parent."""
    children: dict[str | None, list[dict]] = {}
    for s in sorted(spans, key=lambda s: s["start_ns"]):
        children.setdefault(s["parent_id"], []).append(s)

    def layout(node: dict, t: int) -> int:
        node["start_ns"] = t
        cursor = t + int(rng.uniform(0.2, 1.5) * 1e6)
        for ch in children.get(node["span_id"], []):
            cursor = layout(ch, cursor + int(rng.uniform(0.1, 0.8) * 1e6))
        kind = node["kind"]
        if kind == "llm":
            own = float(node["attributes"].get("latency_ms", 300.0))
        elif kind in ("tool", "retrieval"):
            own = rng.uniform(15, 140)
        else:
            own = rng.uniform(1, 6)
        node["end_ns"] = max(cursor, t + int(own * 1e6)) + int(rng.uniform(0.1, 2) * 1e6)
        return node["end_ns"]

    for root in children.get(None, []):
        layout(root, start_ns)


def seed(db_url: str = "sqlite:///plumbline.db", days: int = 14, sessions_per_day: int = 160,
         now_ns: int | None = None, root: Path | None = None, quiet: bool = False) -> None:
    import sys

    root = root or Path(__file__).resolve().parents[1]
    if str(root) not in sys.path:
        sys.path.insert(0, str(root))
    from examples.support_agent import tools as tools_mod
    from examples.support_agent.agent import SupportAgent
    from examples.support_agent.app import scorers as make_scorers
    from examples.support_agent.build_dataset import build

    from .evals import ContainsAll, run_eval
    from .gate import evaluate_gate, load_config, render_markdown
    from .sdk import MemoryExporter, Tracer
    from .sdk import tracer as tracer_mod
    from .server import service
    from .server.db import make_engine, make_session_factory
    from .stats.online import assign_variant

    log = (lambda *a: None) if quiet else print
    root = root or Path(__file__).resolve().parents[1]
    engine = make_engine(db_url)
    db = make_session_factory(engine)()
    rng = random.Random(42)
    now_ns = now_ns or time.time_ns()
    t0 = now_ns - days * DAY_NS
    golden = build()
    service.save_dataset(db, golden, "Golden set for the Acme support agent (214 examples)")

    # ---- production traffic ---------------------------------------------------
    pool = [e for e in golden if "prompt_injection" not in e.tags] + \
           [e for e in golden if "prompt_injection" in e.tags][:6]
    agents = {v: SupportAgent(prompt_version=v) for v in ("v1", "v2", "v4")}
    correct = ContainsAll()
    exp1 = {"key": "rules-v2", "variants": ["v1", "v2"], "start": 2, "end": 6}
    exp2 = {"key": "concise-v4", "variants": ["v2", "v4"], "start": 9, "end": days}
    service.create_experiment(
        db, exp1["key"], "Explicit tool and safety rules",
        [{"name": "control", "prompt_version": "v1", "weight": 1},
         {"name": "treatment", "prompt_version": "v2", "weight": 1}], metric="resolved",
        hypothesis="Requiring lookup_order/search_kb before answering raises the resolved rate.",
        mde=0.05, ts_ns=t0 + exp1["start"] * DAY_NS)
    service.create_experiment(
        db, exp2["key"], "Concise answers (40-word cap)",
        [{"name": "control", "prompt_version": "v2", "weight": 1},
         {"name": "treatment", "prompt_version": "v4", "weight": 1}], metric="resolved",
        hypothesis="Shorter answers cut cost and latency without hurting resolution.",
        mde=0.03, ts_ns=t0 + exp2["start"] * DAY_NS)
    outage = (t0 + 7 * DAY_NS + 14 * HOUR_NS, t0 + 7 * DAY_NS + 17 * HOUR_NS)
    real_lookup = tools_mod.lookup_order

    from .sdk import trace

    @trace(name="tool.lookup_order", kind="tool")
    def flaky_lookup(order_id: str) -> str:
        raise TimeoutError("order-service timed out after 5000 ms")

    capture = MemoryExporter()
    prev = tracer_mod._default_tracer
    tracer_mod._default_tracer = Tracer(project="acme-support", exporter=capture,
                                        release=None)
    events: dict[str, list[dict]] = {exp1["key"]: [], exp2["key"]: []}
    n_traces = 0
    try:
        for day in range(days):
            for _ in range(sessions_per_day):
                # diurnal traffic shape: busier 9:00-21:00
                hour = rng.choices(range(24), weights=[1, 1, 1, 1, 1, 2, 3, 5, 7, 9, 10, 10, 10, 10,
                                                       10, 10, 9, 9, 8, 8, 7, 5, 3, 2])[0]
                ts = t0 + day * DAY_NS + hour * HOUR_NS + rng.randrange(HOUR_NS)
                if ts > now_ns:
                    continue
                user = f"u{rng.randrange(40_000):05d}"
                ex = rng.choice(pool)
                exp = None
                if exp1["start"] <= day < exp1["end"]:
                    exp = exp1
                elif day >= exp2["start"]:
                    exp = exp2
                if exp:
                    arm = assign_variant(exp["key"], user, ["control", "treatment"])
                    version = exp["variants"][0 if arm == "control" else 1]
                else:
                    arm, version = None, "v1" if day < exp1["end"] else "v2"
                in_outage = outage[0] <= ts < outage[1]
                tools_mod.lookup_order = flaky_lookup if in_outage and rng.random() < 0.6 \
                    else real_lookup
                before = len(capture.spans)
                from .sdk.context import eval_seed
                tok = eval_seed.set(rng.randrange(10**6))
                try:
                    out = agents[version].answer(ex.input["question"], user_id=user)
                except TimeoutError:
                    out = None
                finally:
                    eval_seed.reset(tok)
                spans = capture.spans[before:]
                _retime(spans, ts, rng)
                tid = spans[0]["trace_id"]
                n_traces += 1
                ok = out is not None and correct(ex, out, spans) == 1.0
                if out is not None and ex.expected.get("should_refuse"):
                    from .evals.scorers import Refusal
                    ok = Refusal()(ex, out, spans) == 1.0
                # users rate ~30% of conversations; happy users rate more often
                resolved = 1.0 if rng.random() < (0.86 if ok else 0.22) else 0.0
                if rng.random() < (0.30 if resolved else 0.38):
                    root_span = next(s for s in spans if s["parent_id"] is None)
                    root_span["attributes"]["_feedback"] = resolved
                if exp:
                    events[exp["key"]].append({"unit_id": user, "variant": arm, "outcome": resolved,
                                               "trace_id": tid, "ts_ns": ts})
    finally:
        tools_mod.lookup_order = real_lookup
        tracer_mod._default_tracer = prev

    feedback = [(s["trace_id"], s["attributes"].pop("_feedback"), s["end_ns"])
                for s in capture.spans if "_feedback" in s["attributes"]]
    for i in range(0, len(capture.spans), 2000):
        service.ingest_spans(db, capture.spans[i:i + 2000])
    for tid, score, ts in feedback:
        service.add_feedback(db, tid, score, ts_ns=ts + 30 * 10**9, commit=False)
    db.commit()
    for key, evs in events.items():
        service.record_events(db, key, evs)
    log(f"production: {n_traces} traces, {len(capture.spans)} spans, {len(feedback)} ratings")

    # ---- offline evals and gates ---------------------------------------------
    cfg = load_config(root / "plumbline.toml")
    scorers = make_scorers()

    def eval_at(name: str, day: float, **params) -> Any:
        from examples.support_agent.app import target

        run = run_eval(target(**params), golden, scorers, name=name, concurrency=8,
                       metadata={"params": params,
                                 "git_sha": f"{rng.getrandbits(40):010x}"})
        run.created_at = (t0 + int(day * DAY_NS)) / 1e9
        offset = int(day * DAY_NS) + t0 - min(s["start_ns"] for s in run.spans)
        for s in run.spans:  # place eval traces on the timeline too
            s["start_ns"] += offset
            s["end_ns"] += offset
        service.save_run(db, run.to_dict())
        service.ingest_spans(db, run.spans)
        return run

    runs = {
        "v1": eval_at("main @ v1 prompt", 0.5, prompt_version="v1"),
        "v2": eval_at("PR #12 explicit tool + safety rules (v2)", 1.4, prompt_version="v2"),
        "v3": eval_at("PR #15 shorten system prompt (v3)", 8.1, prompt_version="v3"),
        "v4": eval_at("PR #16 concise answers (v4)", 8.6, prompt_version="v4"),
        "small": eval_at("PR #19 switch to mock-small model", 11.2, prompt_version="v2",
                         model="mock-small"),
    }
    for base, cand, day, acc in [("v1", "v2", 1.45, ["cost_usd", "latency_ms"]),
                                 ("v2", "v3", 8.15, None), ("v2", "v4", 8.65, None),
                                 ("v2", "small", 11.25, None)]:
        rep = evaluate_gate(runs[base], runs[cand], cfg.metrics, alpha=cfg.alpha, mode=cfg.mode,
                            accept=acc)
        md = render_markdown(rep)
        service.save_gate(db, rep.to_dict(), md, title=runs[cand].name,
                          ts_ns=t0 + int(day * DAY_NS))
        log(f"gate {runs[cand].name}: {rep.status.upper()}")
    db.close()
    engine.dispose()
