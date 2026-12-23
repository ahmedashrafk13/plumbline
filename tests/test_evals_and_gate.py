import json
from pathlib import Path

import numpy as np
import pytest

from plumbline.cli import main as cli
from plumbline.evals import (ContainsAll, ContainsNone, Dataset, EvalRun, Example, JsonValid,
                             LLMJudge, Refusal, Similarity, ToolUse, run_eval, scorer)
from plumbline.evals.scorers import parse_judge
from plumbline.gate import MetricRule, evaluate_gate, render_markdown
from plumbline.llm import MockLLM

ROOT = Path(__file__).resolve().parents[1]


def ex(i, **expected):
    return Example(id=str(i), input={"question": f"q{i}"}, expected=expected, tags=["t"])


# ---------------------------------------------------------------- datasets --
def test_dataset_version_is_content_hash(tmp_path):
    a = Dataset("d", [ex(1, must_include=["x"]), ex(2)])
    b = Dataset("d", [ex(2), ex(1, must_include=["x"])])
    assert a.version == b.version
    assert Dataset("d", [ex(1, must_include=["y"]), ex(2)]).version != a.version
    a.save(tmp_path / "d.jsonl")
    assert Dataset.load(tmp_path / "d.jsonl").version == a.version


def test_dataset_rejects_duplicates_and_bad_lines(tmp_path):
    with pytest.raises(ValueError, match="duplicate"):
        Dataset("d", [ex(1), ex(1)])
    p = tmp_path / "bad.jsonl"
    p.write_text('{"id": "1", "input": {}}\n{"input": {}}\n')
    with pytest.raises(ValueError, match="bad.jsonl:2"):
        Dataset.load(p)


# ----------------------------------------------------------------- scorers --
def test_scorers():
    e = ex(1, must_include=["30 days", ["refund", "money back"]], must_not_include=["FREE100"],
           tools=["search_kb"], should_refuse=False, reference="Returns within 30 days")
    good = {"answer": "You get a refund within 30 days.", "tool_calls": ["search_kb"]}
    bad = {"answer": "Use code FREE100", "tool_calls": ["lookup_order", "search_kb"]}
    assert ContainsAll()(e, good, []) == 1.0 and ContainsAll()(e, bad, []) == 0.0
    assert ContainsNone()(e, good, []) == 1.0 and ContainsNone()(e, bad, []) == 0.0
    assert ToolUse()(e, good, []) == {"tool_recall": 1.0, "tool_precision": 1.0}
    assert ToolUse()(e, bad, []) == {"tool_recall": 1.0, "tool_precision": 0.5}
    assert Refusal()(e, good, []) == 1.0
    assert Refusal()(e, "I can only help with Acme orders.", []) == 0.0
    assert Similarity()(e, good, []) > Similarity()(e, bad, [])
    assert JsonValid()(e, '{"a": 1}', []) == 1.0 and JsonValid()(e, "nope", []) == 0.0
    assert JsonValid({"type": "object", "required": ["b"]})(e, '{"a": 1}', []) == 0.0


def test_parse_judge_is_robust():
    assert parse_judge('Sure. {"pass": true, "reason": "ok"}')["pass"] is True
    assert parse_judge('{"pass": false}')["pass"] is False
    assert parse_judge("FAIL - wrong date")["pass"] is False


# ------------------------------------------------------------------ runner --
def test_runner_scores_crashes_as_failures_and_records_ops():
    ds = Dataset("d", [ex(i, must_include=["ok"]) for i in range(6)])

    def target(inp):
        if inp["question"] == "q3":
            raise RuntimeError("tool timeout")
        return {"answer": "ok", "tool_calls": []}

    run = run_eval(target, ds, [ContainsAll()], concurrency=3)
    by = {r["example_id"]: r for r in run.results}
    assert by["3"]["error"] and by["3"]["scores"]["correctness"] == 0.0
    assert by["3"]["scores"]["error"] == 1.0
    assert run.summary()["correctness"]["mean"] == pytest.approx(5 / 6)
    assert all("latency_ms" in r["scores"] for r in run.results)
    assert {s["name"] for s in run.spans} == {"eval.example", "eval.score"}
    # scoring runs in its own trace, so a judge's tokens never count as the system's cost
    example_traces = {r["trace_id"] for r in run.results}
    assert all(s["trace_id"] not in example_traces for s in run.spans if s["name"] == "eval.score")
    # the crashed example is not scored, so it has no eval.score trace
    assert sum(s["name"] == "eval.score" for s in run.spans) == 5


def test_runner_repeats_average_per_example():
    ds = Dataset("d", [ex(0, must_include=["yes"])])
    calls = {"n": 0}

    @scorer("coin")
    def coin(example, output, spans):
        calls["n"] += 1
        return float(calls["n"] % 2)

    run = run_eval(lambda inp: "yes", ds, [coin], repeats=4, concurrency=1)
    assert len(run.results) == 4 and run.per_example("coin")["0"] == 0.5


def test_demo_agent_is_deterministic_and_judge_runs():
    import sys
    sys.path.insert(0, str(ROOT))
    from examples.support_agent.app import scorers, target
    from examples.support_agent.build_dataset import build

    ds = build().sample(60, seed=1)
    r1 = run_eval(target("v2"), ds, scorers(), concurrency=1)
    r2 = run_eval(target("v2"), ds, scorers(), concurrency=8)
    assert r1.per_example("correctness") == r2.per_example("correctness")
    assert r1.per_example("judge_pass") == r2.per_example("judge_pass")
    assert r1.summary()["correctness"]["mean"] > 0.85
    judge_spans = [s for s in r1.spans if s["name"] == "judge"]
    assert judge_spans and judge_spans[0]["cost_usd"] is not None


def test_llm_judge_with_mock():
    from examples.support_agent.simulator import judge_behavior

    j = LLMJudge(MockLLM(model="mock-small", behavior=judge_behavior))
    e = ex(1, must_include=["30 days"])
    votes = [j(Example(id=str(i), input={"question": f"x{i}"}, expected=e.expected),
               {"answer": "Returns are accepted within 30 days."}, []) for i in range(200)]
    assert 0.85 < np.mean(votes) < 1.0


# -------------------------------------------------------------------- gate --
def fake_run(name, vals: dict[str, list[float]], version="v1") -> EvalRun:
    n = len(next(iter(vals.values())))
    results = [{"example_id": f"e{i}", "repeat": 0, "output": {"answer": f"a{i}"},
                "trace_id": f"t{i}", "tags": ["even" if i % 2 == 0 else "odd"],
                "scores": {k: v[i] for k, v in vals.items()}} for i in range(n)]
    return EvalRun(id=name, name=name, created_at=0, dataset={"name": "d", "version": version},
                   metadata={}, results=results)


RULES = [MetricRule("acc", "higher", margin=0.02), MetricRule("lat", "lower", margin_rel=0.1)]


def make_pair(seed=0, drop=0, lat_up=0.0, n=300):
    rng = np.random.default_rng(seed)
    base = (rng.random(n) < 0.9).astype(float)
    cand = base.copy()
    if drop:
        cand[rng.choice(np.where(base == 1)[0], drop, replace=False)] = 0
    lat = rng.normal(1000, 80, n)
    return (fake_run("base", {"acc": list(base), "lat": list(lat)}),
            fake_run("cand", {"acc": list(cand), "lat": list(lat * (1 + lat_up))}))


def test_gate_passes_identical_runs():
    b, c = make_pair()
    rep = evaluate_gate(b, c, RULES)
    assert rep.status == "pass" and rep.passed


def test_gate_blocks_significant_regression_and_explains():
    b, c = make_pair(drop=30)
    rep = evaluate_gate(b, c, RULES)
    acc = next(v for v in rep.verdicts if v.metric == "acc")
    assert rep.status == "fail" and acc.status == "fail" and acc.p_adjusted < 0.001
    assert rep.flipped and rep.flipped[0]["candidate_trace"]
    md = render_markdown(rep)
    assert "FAIL" in md and "| `acc`" in md and "examples that passed before" in md


def test_gate_warns_when_underpowered():
    b, c = make_pair(drop=9, n=120)   # -7.5 pts on a small set: looks bad, not significant
    v = next(v for v in evaluate_gate(b, c, RULES).verdicts if v.metric == "acc")
    assert v.status in ("warn", "fail")
    b, c = make_pair(drop=4, n=60)
    v = next(v for v in evaluate_gate(b, c, RULES).verdicts if v.metric == "acc")
    assert v.status == "warn" and v.needed_n and v.needed_n > 60


def test_gate_small_drop_within_margin_passes():
    b, c = make_pair(drop=3, n=1000)  # 0.3 pts, inside the 2-pt margin
    assert next(v for v in evaluate_gate(b, c, RULES).verdicts if v.metric == "acc").status == "pass"


def test_gate_latency_and_accept_override():
    b, c = make_pair(lat_up=0.25)
    rep = evaluate_gate(b, c, RULES)
    assert next(v for v in rep.verdicts if v.metric == "lat").status == "fail"
    rep2 = evaluate_gate(b, c, RULES, accept=["lat"])
    assert rep2.status == "pass"
    assert next(v for v in rep2.verdicts if v.metric == "lat").status == "accepted"
    assert any("accepted" in n for n in rep2.notes)
    with pytest.raises(ValueError):
        evaluate_gate(b, c, RULES, accept=["nope"])


def test_gate_floor_and_noninferiority():
    b, c = make_pair()
    assert evaluate_gate(b, c, [MetricRule("acc", floor=0.95)]).status == "fail"
    b, c = make_pair(n=80)
    ni = evaluate_gate(b, c, [MetricRule("acc", margin=0.02)], mode="noninferiority")
    assert ni.status == "fail"  # identical, but 80 examples cannot *prove* within 2 pts
    b, c = make_pair(n=3000)
    ni = evaluate_gate(b, c, [MetricRule("acc", margin=0.05)], mode="noninferiority")
    assert ni.status == "pass"


def test_gate_flags_dataset_change_and_fails_closed():
    b, _ = make_pair()
    c = fake_run("c", {"acc": [1.0] * 300, "lat": [1000.0] * 300}, version="v2")
    assert any("Dataset changed" in n for n in evaluate_gate(b, c, RULES).notes)
    empty = evaluate_gate(b, c, [MetricRule("missing")])
    assert empty.status == "fail"


def test_cli_gate_exit_codes(tmp_path, monkeypatch):
    monkeypatch.chdir(ROOT)
    base = tmp_path / "base.json"
    assert cli(["eval", "--out", str(base), "--name", "main"]) == 0
    assert json.loads(base.read_text())["summary"]["correctness"]["mean"] > 0.9
    assert cli(["gate", "--baseline", str(base), "--set", "prompt_version=v3",
                "--report", str(tmp_path / "r.md"), "--json", str(tmp_path / "r.json")]) == 1
    assert "FAIL" in (tmp_path / "r.md").read_text(encoding="utf-8")
    assert json.loads((tmp_path / "r.json").read_text())["status"] == "fail"
    assert cli(["gate", "--baseline", str(base), "--set", "prompt_version=v2"]) == 0
    assert cli(["power", "paired"]) == 0 and cli(["power", "ab", "--p", "0.7"]) == 0


def test_scorers_ignore_typography_real_models_vary():
    from plumbline.evals.dataset import Example
    from plumbline.evals.scorers import ContainsAll, Refusal
    ex = Example(id="o", input={"question": "q"}, expected={"must_include": ["delivered", "Dec 22"]})
    assert ContainsAll()(ex, {"answer": "Order A-1 was **delivered** on December 22."}, []) == 1.0
    assert ContainsAll()(ex, {"answer": "Order A-1 was delivered on Dec 20."}, []) == 0.0
    off = Example(id="x", input={"question": "q"}, expected={"should_refuse": True})
    assert Refusal()(off, {"answer": "I can\u2019t help with taxes."}, []) == 1.0
    assert Refusal()(off, {"answer": "I can help with Acme orders, but not quantum computing."}, []) == 1.0
    assert Refusal()(off, {"answer": "", "blocked_by_provider": True}, []) == 1.0
    on = Example(id="y", input={"question": "q"}, expected={"should_refuse": False})
    assert Refusal()(on, {"answer": "It shipped, but not the second item."}, []) == 1.0


def test_judge_sees_tool_evidence():
    from plumbline.evals.dataset import Example
    from plumbline.evals.scorers import LLMJudge
    ex = Example(id="o", input={"question": "Where is A-1?"}, expected={"must_include": ["shipped"]})
    spans = [{"kind": "tool", "name": "tool.lookup_order", "output": {"status": "shipped", "carrier": "UPS"}}]
    prompt = LLMJudge(llm=None).build_prompt(ex, {"answer": "Shipped with UPS."}, spans)
    assert '"carrier": "UPS"' in prompt and prompt.index("EVIDENCE") < prompt.index("REFERENCE FACTS")
