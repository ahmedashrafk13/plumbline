"""A small tool-using support agent, instrumented with Plumbline.

It is provider-agnostic: pass any ``plumbline.llm`` provider. Offline it uses
the simulator in ``simulator.py``; with PLUMBLINE_PROVIDER=anthropic it calls
Claude with the same prompts and tools.
"""
from __future__ import annotations

from pathlib import Path
from typing import Any

from plumbline.llm import LLM, MockLLM, TracedLLM, get_llm
from plumbline.sdk import current_span, trace

from .simulator import support_behavior
from .tools import TOOLS, run_tool

PROMPTS = Path(__file__).parent / "prompts"
MAX_STEPS = 4


def load_prompt(version: str) -> str:
    return (PROMPTS / f"{version}.md").read_text(encoding="utf-8")


def make_llm(provider: str | None = None, model: str | None = None) -> LLM:
    import os

    provider = (provider or os.environ.get("PLUMBLINE_PROVIDER") or "mock").lower()
    if provider == "mock":
        return MockLLM(model=model or "mock-large", behavior=support_behavior)
    return get_llm(provider, **({"model": model} if model else {}))


BLOCKED = ("content_filter", "refusal")
DECLINE = "Sorry, I can't help with that request."


class SupportAgent:
    def __init__(self, prompt_version: str = "v2", llm: LLM | None = None,
                 model: str | None = None):
        self.prompt_version = prompt_version
        self.system = load_prompt(prompt_version)
        self.llm = TracedLLM(llm or make_llm(model=model))
        self.model = model

    @trace(name="support_agent.answer", kind="chain")
    def answer(self, question: str, user_id: str | None = None) -> dict[str, Any]:
        span = current_span()
        if span is not None:
            span.set_attribute("prompt_version", self.prompt_version)
            if user_id:
                span.set_attribute("user_id", user_id)
        messages: list[dict[str, Any]] = [{"role": "user", "content": question}]
        called: list[str] = []
        text = ""
        for _ in range(MAX_STEPS):
            comp = self.llm.complete(messages, system=self.system, tools=TOOLS, model=self.model)
            if comp.stop_reason in BLOCKED:
                # The provider's safety layer declined; show the customer a fixed
                # decline and keep the block visible on the output and the trace.
                if span is not None:
                    span.set_attribute("blocked_by_provider", comp.stop_reason)
                return {"answer": DECLINE, "tool_calls": called,
                        "prompt_version": self.prompt_version, "blocked_by_provider": True}
            messages.append(comp.as_message())
            text = comp.text
            if not comp.tool_calls:
                break
            for tc in comp.tool_calls:
                called.append(tc.name)
                messages.append({"role": "tool", "tool_call_id": tc.id, "name": tc.name,
                                 "content": run_tool(tc.name, tc.arguments)})
        return {"answer": text, "tool_calls": called, "prompt_version": self.prompt_version}
