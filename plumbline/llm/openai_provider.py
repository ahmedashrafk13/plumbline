"""OpenAI adapter (official ``openai`` SDK, Chat Completions with tools).

Set the model with ``model=`` or PLUMBLINE_MODEL; there is no default because
model names change and a wrong default fails late.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .base import Completion, ToolCall


class OpenAILLM:
    name = "openai"

    def __init__(self, model: str | None = None, client: Any = None):
        if client is None:
            import openai
            client = openai.OpenAI()
        self.client = client
        self.model = model or os.environ.get("PLUMBLINE_MODEL")
        if not self.model:
            raise ValueError("OpenAILLM needs model= or PLUMBLINE_MODEL")

    @staticmethod
    def _to_wire(messages, system):
        wire: list[dict[str, Any]] = []
        if system:
            wire.append({"role": "system", "content": system})
        for m in messages:
            if m["role"] == "tool":
                wire.append({"role": "tool", "tool_call_id": m["tool_call_id"],
                             "content": str(m["content"])})
            elif m["role"] == "assistant":
                msg: dict[str, Any] = {"role": "assistant", "content": m.get("content") or None}
                if m.get("tool_calls"):
                    msg["tool_calls"] = [{"id": tc.id, "type": "function",
                                          "function": {"name": tc.name,
                                                       "arguments": json.dumps(tc.arguments)}}
                                         for tc in m["tool_calls"]]
                wire.append(msg)
            else:
                wire.append({"role": m["role"], "content": m["content"]})
        return wire

    def complete(self, messages, *, system=None, tools=None, model=None,
                 max_tokens=2048, seed=None) -> Completion:
        kwargs: dict[str, Any] = {"model": model or self.model,
                                  "messages": self._to_wire(messages, system),
                                  "max_tokens": max_tokens}
        if seed is not None:
            kwargs["seed"] = seed
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools]
        t0 = time.perf_counter()
        resp = self.client.chat.completions.create(**kwargs)
        latency = (time.perf_counter() - t0) * 1000
        choice = resp.choices[0]
        calls = [ToolCall(id=tc.id, name=tc.function.name,
                          arguments=json.loads(tc.function.arguments or "{}"))
                 for tc in (choice.message.tool_calls or [])]
        return Completion(text=choice.message.content or "", model=resp.model,
                          prompt_tokens=resp.usage.prompt_tokens,
                          completion_tokens=resp.usage.completion_tokens,
                          tool_calls=calls, stop_reason=choice.finish_reason or "stop",
                          latency_ms=latency)
