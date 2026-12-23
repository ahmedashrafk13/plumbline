import time

import pytest
from fastapi.testclient import TestClient

from plumbline.evals import Dataset, Example, run_eval
from plumbline.evals.scorers import ContainsAll
from plumbline.sdk import MemoryExporter, Tracer, trace
from plumbline.sdk import tracer as tmod
from plumbline.server.app import create_app


@pytest.fixture
def client(tmp_path, monkeypatch):
    monkeypatch.delenv("PLUMBLINE_API_KEY", raising=False)
    monkeypatch.setenv("PLUMBLINE_WEB_DIST", str(tmp_path / "nodist"))
    with TestClient(create_app(f"sqlite:///{tmp_path / 't.db'}")) as c:
        yield c


def make_spans(question="Where is A-10001? email me at a@b.co", fail=False):
    exp = MemoryExporter()
    prev = tmod._default_tracer
    tmod._default_tracer = Tracer(project="p", exporter=exp)

    @trace(name="tool.lookup", kind="tool")
    def tool():
        if fail:
            raise TimeoutError("down")
        return "ok"

    @trace(name="agent")
    def agent(question):
        from plumbline.sdk import current_span
        current_span().set_attribute("prompt_version", "v9")
        with tmod.get_tracer().span("llm", kind="llm") as s:
            s.set_usage("mock-large", 100, 20)
            s.set_attribute("latency_ms", 300)
        return {"answer": tool()}

    try:
        agent(question)
    except TimeoutError:
        pass
    finally:
        tmod._default_tracer = prev
    return exp.spans


def test_ingest_list_detail_redaction_and_dedupe(client):
    spans = make_spans()
    r = client.post("/v1/spans", json={"spans": spans}).json()
    assert r == {"accepted": 3, "duplicates": 0}
    assert client.post("/v1/spans", json={"spans": spans}).json()["duplicates"] == 3
    lst = client.get("/v1/traces").json()
    assert lst["total"] == 1
    t = lst["items"][0]
    assert t["prompt_version"] == "v9" and t["llm_calls"] == 1 and t["total_tokens"] == 120
    assert "a@b.co" not in t["input_preview"] and "[EMAIL]" in t["input_preview"]
    d = client.get(f"/v1/traces/{t['trace_id']}").json()
    assert len(d["spans"]) == 3 and d["trace"]["cost_usd"] > 0
    assert client.get("/v1/traces/nope").status_code == 404
    assert client.get("/v1/traces", params={"q": "A-10001"}).json()["total"] == 1
    assert client.get("/v1/traces", params={"q": "zzz"}).json()["total"] == 0


def test_errors_feedback_and_overview(client):
    client.post("/v1/spans", json={"spans": make_spans(fail=True)})
    client.post("/v1/spans", json={"spans": make_spans()})
    items = client.get("/v1/traces").json()["items"]
    assert {i["status"] for i in items} == {"error", "ok"}
    assert client.get("/v1/traces", params={"status": "error"}).json()["total"] == 1
    tid = items[0]["trace_id"]
    assert client.post("/v1/feedback", json={"trace_id": tid, "score": 1}).status_code == 200
    assert client.post("/v1/feedback", json={"trace_id": tid, "score": 3}).status_code == 422
    ov = client.get("/v1/overview", params={"hours": 24}).json()
    assert ov["totals"]["traces"] == 2 and ov["totals"]["error_rate"] == 0.5
    assert ov["totals"]["feedback_n"] == 1 and ov["models"][0]["model"] == "mock-large"


def test_span_validation(client):
    assert client.post("/v1/spans", json={"spans": [{"name": "x"}]}).status_code == 422


def test_runs_compare_and_gates(client):
    ds = Dataset("d", [Example(id=str(i), input={"question": str(i)}, expected={"must_include": ["ok"]})
                       for i in range(40)])
    good = run_eval(lambda inp: "ok", ds, [ContainsAll()], name="good")
    bad = run_eval(lambda inp: "ok" if int(inp["question"]) % 3 else "no", ds, [ContainsAll()], name="bad")
    for r in (good, bad):
        assert client.post("/v1/runs", json=r.to_dict()).json()["duplicate"] is False
    assert client.post("/v1/runs", json=good.to_dict()).json()["duplicate"] is True
    assert len(client.get("/v1/runs").json()) == 2
    detail = client.get(f"/v1/runs/{good.id}").json()
    assert len(detail["results"]) == 40
    cmp = client.get("/v1/compare", params={"baseline": good.id, "candidate": bad.id}).json()
    assert cmp["status"] == "fail"
    gid = client.post("/v1/gates", json={"report": cmp, "markdown": "# x", "title": "PR 1"}).json()["id"]
    assert client.get("/v1/gates").json()[0]["status"] == "fail"
    assert client.get(f"/v1/gates/{gid}").json()["markdown"] == "# x"


def test_datasets_and_trace_promotion(client):
    body = {"name": "gold", "examples": [{"id": "a", "input": {"question": "q"}}]}
    v1 = client.post("/v1/datasets", json=body).json()["version"]
    assert client.post("/v1/datasets", json=body).json()["version"] == v1  # idempotent
    client.post("/v1/spans", json={"spans": make_spans()})
    tid = client.get("/v1/traces").json()["items"][0]["trace_id"]
    r = client.post("/v1/datasets/gold/from-trace", json={"trace_id": tid, "tags": ["prod"]})
    assert r.status_code == 200 and r.json()["version"] != v1 and r.json()["n"] == 2
    assert client.post("/v1/datasets/gold/from-trace", json={"trace_id": tid}).status_code == 409
    d = client.get("/v1/datasets/gold").json()
    assert len(d["versions"]) == 2 and any(i["metadata"].get("source_trace") == tid for i in d["items"])
    bad = {"name": "x", "examples": [{"id": "a"}]}
    assert client.post("/v1/datasets", json=bad).status_code == 422


def test_experiment_lifecycle(client):
    variants = [{"name": "control", "prompt_version": "v1"}, {"name": "treatment", "prompt_version": "v2"}]
    assert client.post("/v1/experiments", json={"key": "e1", "name": "E", "variants": variants,
                                                "mde": 0.05}).status_code == 200
    assert client.post("/v1/experiments", json={"key": "e1", "name": "E", "variants": variants}).status_code == 409
    import random
    rng = random.Random(0)
    events = []
    for i in range(3000):
        v = client.get("/v1/experiments/e1/assign", params={"unit_id": f"u{i}"}).json()["name"] if i < 20 else (
            "control" if rng.random() < 0.5 else "treatment")
        p = 0.6 if v == "control" else 0.7
        events.append({"unit_id": f"u{i}", "variant": v, "outcome": float(rng.random() < p),
                       "ts_ns": time.time_ns() + i})
    assert client.post("/v1/experiments/e1/events", json={"events": events}).json()["recorded"] == 3000
    a = client.get("/v1/experiments/e1").json()
    assert a["sequential"]["decision"] == "treatment wins" and a["srm_p"] > 0.001
    assert len(a["series"]) > 10 and a["series"][-1]["always_valid_p"] <= a["series"][0]["always_valid_p"]
    bad = client.post("/v1/experiments/e1/events", json={"events": [{"unit_id": "x", "variant": "zz"}]})
    assert bad.status_code == 422
    assert client.get("/v1/experiments/nope").status_code == 404


def test_writes_need_api_key_when_configured(tmp_path, monkeypatch):
    monkeypatch.setenv("PLUMBLINE_API_KEY", "s3cret")
    monkeypatch.setenv("PLUMBLINE_WEB_DIST", str(tmp_path / "nodist"))
    with TestClient(create_app(f"sqlite:///{tmp_path / 'k.db'}")) as c:
        spans = make_spans()
        assert c.post("/v1/spans", json={"spans": spans}).status_code == 401
        assert c.post("/v1/spans", json={"spans": spans},
                      headers={"authorization": "Bearer wrong"}).status_code == 401
        assert c.post("/v1/spans", json={"spans": spans},
                      headers={"authorization": "Bearer s3cret"}).status_code == 200
        assert c.get("/v1/traces").status_code == 200  # reads stay open
