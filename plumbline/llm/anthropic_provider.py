"""Claude adapter (official ``anthropic`` SDK).

Notes for current models:
* Opus 5.5 always thinks; depth is set with ``output_config.effort`` and the
  default there is ``medium``, so we set it explicitly.
* Sampling parameters (temperature/top_p/top_k) are rejected, so none are sent.
* Assistant content is replayed unchanged on the next turn (thinking blocks
  must not be edited), which is why it is kept in ``Completion.native``.
* Server-side refusal fallbacks are on by default (``fallbacks="default"``).
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .base import Completion, Tool, ToolCall

DEFAULT_MODEL = "claude-opus-5-5"


class AnthropicLLM:
    name = "anthropic"

    def __init__(self, model: str | None = None, effort: str = "medium",
                 fallbacks: bool = True, client: Any = None):
        if client is None:
            import anthropic
            client = anthropic.Anthropic()
        self.client = client
        self.model = model or os.environ.get("PLUMBLINE_MODEL") or DEFAULT_MODEL
        self.effort = effort
        self.fallbacks = fallbacks

    @staticmethod
    def _to_wire(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
        wire: list[dict[str, Any]] = []
        pending_results: list[dict[str, Any]] = []
        for m in messages:
            if m["role"] == "tool":
                pending_results.append({"type": "tool_result", "tool_use_id": m["tool_call_id"],
                                        "content": str(m["content"]),
                                        **({"is_error": True} if m.get("is_error") else {})})
                continue
            if pending_results:  # all results of one turn go in a single user message
                wire.append({"role": "user", "content": pending_results})
                pending_results = []
            if m["role"] == "assistant":
                if m.get("_native") is not None:
                    wire.append({"role": "assistant", "content": m["_native"]})
                    continue
                blocks: list[dict[str, Any]] = []
                if m.get("content"):
                    blocks.append({"type": "text", "text": m["content"]})
                for tc in m.get("tool_calls") or []:
                    blocks.append({"type": "tool_use", "id": tc.id, "name": tc.name,
                                   "input": tc.arguments})
                wire.append({"role": "assistant", "content": blocks})
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        if pending_results:
            wire.append({"role": "user", "content": pending_results})
        return wire

    def complete(self, messages, *, system=None, tools=None, model=None,
                 max_tokens=16000, seed=None) -> Completion:
        kwargs: dict[str, Any] = {
            "model": model or self.model,
            "max_tokens": max_tokens,
            "messages": self._to_wire(messages),
            "output_config": {"effort": self.effort},
        }
        if system:
            kwargs["system"] = system
        if tools:
            kwargs["tools"] = [{"name": t.name, "description": t.description,
                                "input_schema": t.parameters} for t in tools]
        t0 = time.perf_counter()
        if self.fallbacks:
            resp = self.client.beta.messages.create(
                betas=["server-side-fallback-2026-07-01"], fallbacks="default", **kwargs)
        else:
            resp = self.client.messages.create(**kwargs)
        latency = (time.perf_counter() - t0) * 1000

        text_parts, calls = [], []
        for block in resp.content:
            if block.type == "text":
                text_parts.append(block.text)
            elif block.type == "tool_use":
                args = block.input if isinstance(block.input, dict) else json.loads(block.input)
                calls.append(ToolCall(id=block.id, name=block.name, arguments=args))
        return Completion(
            text="".join(text_parts), model=resp.model,
            prompt_tokens=resp.usage.input_tokens, completion_tokens=resp.usage.output_tokens,
            tool_calls=calls, stop_reason=resp.stop_reason or "end_turn", latency_ms=latency,
            native=[b.model_dump(exclude_none=True) for b in resp.content],
        )
