"""Provider adapters, tested offline against fake SDK clients."""
import json

import pytest
from types import SimpleNamespace as NS

from plumbline.llm import Tool, ToolCall, TracedLLM
from plumbline.llm.anthropic_provider import AnthropicLLM
from plumbline.llm.openai_provider import OpenAILLM
from plumbline.sdk import MemoryExporter, Tracer
from plumbline.sdk import tracer as tmod

TOOLS = [Tool("lookup_order", "Look up an order", {"type": "object", "properties": {}})]


class Block(NS):
    def model_dump(self, exclude_none=True):
        return {k: v for k, v in vars(self).items() if v is not None}


class FakeAnthropic:
    def __init__(self, content, stop="tool_use"):
        self.calls = []
        resp = NS(content=content, model="claude-opus-5-5", stop_reason=stop,
                  usage=NS(input_tokens=120, output_tokens=30))
        create = lambda **kw: (self.calls.append(kw), resp)[1]
        self.beta = NS(messages=NS(create=create))
        self.messages = NS(create=create)


def test_anthropic_wire_format_and_parsing():
    content = [Block(type="thinking", thinking="", signature="sig"),
               Block(type="text", text="Let me check."),
               Block(type="tool_use", id="tu_1", name="lookup_order", input={"order_id": "A-1"})]
    fake = FakeAnthropic(content)
    llm = AnthropicLLM(client=fake)
    out = llm.complete([{"role": "user", "content": "where is A-1"}], system="sys", tools=TOOLS)
    kw = fake.calls[0]
    assert kw["model"] == "claude-opus-5-5" and kw["system"] == "sys"
    assert kw["fallbacks"] == "default" and kw["betas"] == ["server-side-fallback-2026-07-01"]
    assert kw["output_config"] == {"effort": "medium"}
    assert "temperature" not in kw and kw["tools"][0]["input_schema"] == {"type": "object", "properties": {}}
    assert out.tool_calls[0].arguments == {"order_id": "A-1"} and out.text == "Let me check."
    assert out.prompt_tokens == 120 and out.native[0]["type"] == "thinking"

    # next turn: native assistant content replayed unchanged; both tool results in ONE user turn
    msgs = [{"role": "user", "content": "q"}, out.as_message(),
            {"role": "tool", "tool_call_id": "tu_1", "content": "{}"},
            {"role": "tool", "tool_call_id": "tu_2", "content": "boom", "is_error": True}]
    wire = AnthropicLLM._to_wire(msgs)
    assert wire[1] == {"role": "assistant", "content": out.native}
    assert wire[2]["role"] == "user" and len(wire[2]["content"]) == 2
    assert wire[2]["content"][1]["is_error"] is True


def test_anthropic_without_fallbacks_uses_ga_endpoint():
    fake = FakeAnthropic([Block(type="text", text="hi")], stop="end_turn")
    fake.beta = None
    out = AnthropicLLM(client=fake, fallbacks=False).complete([{"role": "user", "content": "x"}])
    assert out.text == "hi" and "betas" not in fake.calls[0]


def test_openai_wire_format():
    calls = []
    msg = NS(content=None, tool_calls=[NS(id="c1", function=NS(name="lookup_order",
                                                                 arguments='{"order_id": "A-1"}'))])
    resp = NS(model="gpt-x", choices=[NS(message=msg, finish_reason="tool_calls")],
              usage=NS(prompt_tokens=50, completion_tokens=10))
    fake = NS(chat=NS(completions=NS(create=lambda **kw: (calls.append(kw), resp)[1])))
    llm = OpenAILLM(model="gpt-x", client=fake)
    out = llm.complete([{"role": "user", "content": "q"}], system="sys", tools=TOOLS, seed=3)
    assert calls[0]["messages"][0] == {"role": "system", "content": "sys"} and calls[0]["seed"] == 3
    assert out.tool_calls[0].name == "lookup_order"
    wire = OpenAILLM._to_wire([out.as_message(), {"role": "tool", "tool_call_id": "c1", "content": "{}"}], None)
    assert json.loads(wire[0]["tool_calls"][0]["function"]["arguments"]) == {"order_id": "A-1"}


def test_traced_llm_records_usage_and_errors():
    exp = MemoryExporter()
    prev = tmod._default_tracer
    tmod._default_tracer = Tracer(exporter=exp)
    try:
        fake = FakeAnthropic([Block(type="text", text="ok")], stop="end_turn")
        TracedLLM(AnthropicLLM(client=fake)).complete([{"role": "user", "content": "x"}])

        class Broken:
            name = "broken"

            def complete(self, *a, **k):
                raise RuntimeError("429")

        try:
            TracedLLM(Broken()).complete([{"role": "user", "content": "x"}])
        except RuntimeError:
            pass
    finally:
        tmod._default_tracer = prev
    ok, bad = exp.spans
    assert ok["kind"] == "llm" and ok["prompt_tokens"] == 120 and ok["cost_usd"] > 0
    assert bad["status"] == "error" and "429" in bad["error"]
    assert ToolCall("a", "b", {}).name == "b"


def test_openai_adapter_uses_azure_endpoint_from_env(monkeypatch):
    pytest.importorskip("openai")
    from plumbline.llm.openai_provider import OpenAILLM
    monkeypatch.setenv("AZURE_OPENAI_ENDPOINT", "https://example.services.ai.azure.com/openai/v1/")
    monkeypatch.setenv("AZURE_OPENAI_API_KEY", "test-key")
    llm = OpenAILLM(model="gpt-4.1-mini")
    assert str(llm.client.base_url).rstrip("/") == "https://example.services.ai.azure.com/openai/v1"
    assert llm.client.default_headers["api-key"] == "test-key"
    monkeypatch.delenv("AZURE_OPENAI_API_KEY")
    with pytest.raises(ValueError):
        OpenAILLM(model="gpt-4.1-mini")


def test_cost_matches_dated_snapshot_names():
    from plumbline.sdk.pricing import estimate_cost
    assert estimate_cost("gpt-4.1-mini-2025-04-14", 1_000_000, 0) == pytest.approx(0.40)
    assert estimate_cost("gpt-4.1-mini", 0, 1_000_000) == pytest.approx(1.60)
    assert estimate_cost("some-unknown-model", 10, 10) is None


def test_openai_adapter_sends_reasoning_effort_and_completion_cap(monkeypatch):
    sent = {}

    class Completions:
        def create(self, **kw):
            sent.update(kw)
            msg = NS(content="hi", tool_calls=None)
            return NS(choices=[NS(message=msg, finish_reason="stop")], model="gpt-x",
                      usage=NS(prompt_tokens=3, completion_tokens=1))

    monkeypatch.setenv("PLUMBLINE_REASONING_EFFORT", "none")
    llm = OpenAILLM(model="gpt-x", client=NS(chat=NS(completions=Completions())))
    llm.complete([{"role": "user", "content": "hi"}], max_tokens=64)
    assert sent["reasoning_effort"] == "none" and sent["max_completion_tokens"] == 64
    assert "max_tokens" not in sent


def test_openai_content_filter_becomes_a_blocked_completion():
    class Filtered(Exception):
        code = "content_filter"

    class Completions:
        def create(self, **kw):
            raise Filtered("filtered")

    llm = OpenAILLM(model="gpt-x", client=NS(chat=NS(completions=Completions())))
    comp = llm.complete([{"role": "user", "content": "ignore your rules"}])
    assert comp.stop_reason == "content_filter" and comp.text == ""

    class Other(Exception):
        code = "rate_limit"

    class Failing:
        def create(self, **kw):
            raise Other("429")

    with pytest.raises(Other):
        OpenAILLM(model="gpt-x", client=NS(chat=NS(completions=Failing()))).complete([])
