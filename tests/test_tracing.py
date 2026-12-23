import asyncio
import contextvars
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import pytest

from plumbline.sdk import MemoryExporter, Tracer, span, trace
from plumbline.sdk import tracer as tmod
from plumbline.sdk.exporters import HttpExporter, JsonlExporter
from plumbline.sdk.pricing import estimate_cost
from plumbline.sdk.redact import redact, redact_text


@pytest.fixture
def mem():
    exp = MemoryExporter()
    prev = tmod._default_tracer
    tmod._default_tracer = Tracer(project="t", exporter=exp)
    yield exp
    tmod._default_tracer = prev


def test_nesting_and_capture(mem):
    @trace(kind="tool")
    def tool(x, y=2):
        return x * y

    @trace
    def chain(q):
        with span("retrieve", kind="retrieval") as s:
            s.set_output(["doc"])
        return tool(3)

    assert chain("hi") == 6
    spans = {s["name"]: s for s in mem.spans}
    root = next(s for s in mem.spans if s["parent_id"] is None)
    assert root["input"] == {"q": "hi"} and root["output"] == 6
    assert spans["test_nesting_and_capture.<locals>.tool"]["parent_id"] == root["span_id"]
    assert spans["retrieve"]["parent_id"] == root["span_id"]
    assert len({s["trace_id"] for s in mem.spans}) == 1
    assert all(s["end_ns"] >= s["start_ns"] for s in mem.spans)


def test_errors_are_recorded_and_reraised(mem):
    @trace
    def boom():
        raise KeyError("nope")

    with pytest.raises(KeyError):
        boom()
    assert mem.spans[0]["status"] == "error" and "KeyError" in mem.spans[0]["error"]


def test_async_and_generators(mem):
    @trace
    async def inner(i):
        await asyncio.sleep(0)
        return i

    @trace
    async def outer():
        return await asyncio.gather(inner(1), inner(2))

    @trace
    def stream():
        yield "a"
        yield "b"

    assert asyncio.run(outer()) == [1, 2]
    assert "".join(stream()) == "ab"
    roots = [s for s in mem.spans if s["parent_id"] is None]
    assert {r["name"].split(".")[-1] for r in roots} == {"outer", "stream"}
    assert next(s for s in mem.spans if s["name"].endswith("stream"))["output"] == "ab"
    outer_span = next(s for s in roots if s["name"].endswith("outer"))
    kids = [s for s in mem.spans if s["parent_id"] == outer_span["span_id"]]
    assert len(kids) == 2


def test_threads_with_copied_context(mem):
    @trace
    def work(i):
        return i

    with span("parent") as p:
        with ThreadPoolExecutor(4) as ex:
            # copy the context in the submitting thread, as the eval runner does
            futs = [ex.submit(contextvars.copy_context().run, work, i) for i in range(8)]
            [f.result() for f in futs]
    kids = [s for s in mem.spans if s["parent_id"] == p.span_id]
    assert len(kids) == 8


def test_head_sampling_keeps_or_drops_whole_traces():
    exp = MemoryExporter()
    t = Tracer(exporter=exp, sample_rate=0.3)
    for _ in range(400):
        with t.span("root"):
            with t.span("child"):
                pass
    by_trace = exp.traces()
    assert all(len(v) == 2 for v in by_trace.values())
    assert 0.2 < len(by_trace) / 400 < 0.4
    assert all("_sampled" not in s["attributes"] for s in exp.spans)


def test_unknown_kind_rejected():
    with pytest.raises(ValueError):
        Tracer().start_span("x", kind="bogus")


def test_payloads_are_json_safe_and_bounded(mem):
    class Obj:
        def __init__(self):
            self.a = 1

    with span("x") as s:
        s.set_input({"o": Obj(), "big": "z" * 50_000, "set": {1, 2}})
    rec = mem.spans[0]
    json.dumps(rec)
    assert rec["input"]["o"] == {"a": 1} and rec["input"]["big"].endswith("[truncated]")


def test_usage_and_cost(mem):
    with span("llm", kind="llm") as s:
        s.set_usage("claude-opus-5-5", 1_000_000, 100_000)
    assert mem.spans[0]["cost_usd"] == pytest.approx(4.0 + 2.0)
    assert estimate_cost("unknown-model", 10, 10) is None


def test_http_exporter_spills_when_server_is_down(tmp_path):
    exp = HttpExporter("http://127.0.0.1:9", spill_path=tmp_path / "spill.jsonl",
                       flush_interval=0.05, timeout=0.2)
    exp.export({"span_id": "a", "trace_id": "t"})
    exp.shutdown()
    lines = (tmp_path / "spill.jsonl").read_text().splitlines()
    assert json.loads(lines[0])["span_id"] == "a"


def test_http_exporter_never_blocks_when_full(tmp_path):
    exp = HttpExporter("http://127.0.0.1:9", max_queue=2, spill_path=tmp_path / "s.jsonl",
                       flush_interval=60)
    for i in range(50):
        exp.export({"span_id": str(i), "trace_id": "t"})
    assert exp.dropped > 0
    exp._stop.set()


def test_jsonl_exporter(tmp_path):
    e = JsonlExporter(tmp_path / "x" / "s.jsonl")
    threads = [threading.Thread(target=e.export, args=({"i": i},)) for i in range(20)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len((tmp_path / "x" / "s.jsonl").read_text().splitlines()) == 20


def test_redaction():
    s = "mail me at jane.doe@example.com or +1 (415) 555-0199, card 4111 1111 1111 1111, key sk-abcdefghijklmnop1234"
    out = redact_text(s)
    for secret in ("jane.doe", "555-0199", "4111", "sk-abc"):
        assert secret not in out
    assert "order A-10001 placed 2026-12-01" == redact_text("order A-10001 placed 2026-12-01")
    assert redact_text("ref 1234 5678 9012 3456") == "ref 1234 5678 9012 3456"  # fails Luhn: kept
    assert redact({"a": ["x@y.io", 3]}) == {"a": ["[EMAIL]", 3]}
