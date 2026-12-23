"""Provider-neutral LLM interface.

Messages use one neutral shape so the same agent code runs on any provider:

    {"role": "user", "content": "..."}
    {"role": "assistant", "content": "...", "tool_calls": [ToolCall, ...]}
    {"role": "tool", "tool_call_id": "...", "name": "...", "content": "..."}

Adapters translate to and from each provider's wire format. An adapter may
attach provider-native data to an assistant message under ``"_native"`` (for
example Anthropic content blocks, which must be replayed unchanged); other
adapters ignore it.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Protocol, runtime_checkable


@dataclass
class ToolCall:
    id: str
    name: str
    arguments: dict[str, Any]


@dataclass
class Tool:
    name: str
    description: str
    parameters: dict[str, Any]  # JSON Schema for the arguments


@dataclass
class Completion:
    text: str
    model: str
    prompt_tokens: int
    completion_tokens: int
    tool_calls: list[ToolCall] = field(default_factory=list)
    stop_reason: str = "end_turn"
    latency_ms: float = 0.0
    native: Any = None  # provider-native assistant content, replayed on the next turn

    def as_message(self) -> dict[str, Any]:
        msg: dict[str, Any] = {"role": "assistant", "content": self.text,
                               "tool_calls": self.tool_calls}
        if self.native is not None:
            msg["_native"] = self.native
        return msg


@runtime_checkable
class LLM(Protocol):
    name: str

    def complete(self, messages: list[dict[str, Any]], *, system: str | None = None,
                 tools: list[Tool] | None = None, model: str | None = None,
                 max_tokens: int = 2048, seed: int | None = None) -> Completion: ...


class TracedLLM:
    """Wraps any LLM so every call is recorded as an ``llm`` span with tokens,
    cost, latency and the full prompt/response."""

    def __init__(self, inner: LLM):
        self.inner = inner
        self.name = getattr(inner, "name", type(inner).__name__)

    def complete(self, messages, *, system=None, tools=None, model=None,
                 max_tokens=2048, seed=None) -> Completion:
        from ..sdk.tracer import get_tracer

        tracer = get_tracer()
        s = tracer.start_span(f"{self.name}.complete", kind="llm")
        s.set_input({"system": system, "messages": _plain(messages),
                     "tools": [t.name for t in tools or []]})
        t0 = time.perf_counter()
        try:
            out = self.inner.complete(messages, system=system, tools=tools, model=model,
                                      max_tokens=max_tokens, seed=seed)
            out.latency_ms = out.latency_ms or (time.perf_counter() - t0) * 1000
            s.set_output({"text": out.text,
                          "tool_calls": [vars(tc) for tc in out.tool_calls],
                          "stop_reason": out.stop_reason})
            s.set_usage(out.model, out.prompt_tokens, out.completion_tokens)
            s.set_attribute("latency_ms", round(out.latency_ms, 2))
            s.set_attribute("provider", self.name)
            return out
        except BaseException as exc:
            s.record_error(exc)
            raise
        finally:
            tracer.end_span(s)


def _plain(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out = []
    for m in messages:
        d = {k: v for k, v in m.items() if k != "_native"}
        if d.get("tool_calls"):
            d["tool_calls"] = [vars(tc) if isinstance(tc, ToolCall) else tc
                               for tc in d["tool_calls"]]
        out.append(d)
    return out


def get_llm(provider: str | None = None, **kwargs: Any) -> LLM:
    """Pick a provider by name, or from PLUMBLINE_PROVIDER (default: mock)."""
    import os

    provider = (provider or os.environ.get("PLUMBLINE_PROVIDER") or "mock").lower()
    if provider == "mock":
        from .mock import MockLLM
        return MockLLM(**kwargs)
    if provider == "anthropic":
        from .anthropic_provider import AnthropicLLM
        return AnthropicLLM(**kwargs)
    if provider == "openai":
        from .openai_provider import OpenAILLM
        return OpenAILLM(**kwargs)
    raise ValueError(f"unknown provider {provider!r} (mock | anthropic | openai)")
