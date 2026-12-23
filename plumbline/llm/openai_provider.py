"""OpenAI adapter (official ``openai`` SDK, Chat Completions with tools).

Set the model with ``model=`` or PLUMBLINE_MODEL; there is no default because
model names change and a wrong default fails late.

Azure OpenAI: set AZURE_OPENAI_ENDPOINT to the resource's OpenAI-compatible
``.../openai/v1`` URL and AZURE_OPENAI_API_KEY to its key; the model is the
deployment name. Otherwise the SDK's own OPENAI_API_KEY / OPENAI_BASE_URL apply.

Reasoning models: set PLUMBLINE_REASONING_EFFORT (or OPENAI_REASONING_EFFORT),
e.g. ``none`` where a deployment only allows tools on Chat Completions without
reasoning. Output length is capped with ``max_completion_tokens``, which both
reasoning and non-reasoning models accept.
"""
from __future__ import annotations

import json
import os
import time
from typing import Any

from .base import Completion, ToolCall


# The SDK retries 429s and 5xx with backoff; its default of 2 is too few for a
# rate-limited deployment under an eval's parallel load.
RETRIES = int(os.environ.get("PLUMBLINE_MAX_RETRIES", "8"))


class OpenAILLM:
    name = "openai"

    def __init__(self, model: str | None = None, client: Any = None):
        if client is None:
            client = self._default_client()
        self.client = client
        self.model = model or os.environ.get("PLUMBLINE_MODEL")
        if not self.model:
            raise ValueError("OpenAILLM needs model= or PLUMBLINE_MODEL")

    @staticmethod
    def _default_client() -> Any:
        import openai
        endpoint = os.environ.get("AZURE_OPENAI_ENDPOINT")
        if endpoint:
            key = os.environ.get("AZURE_OPENAI_API_KEY")
            if not key:
                raise ValueError("AZURE_OPENAI_ENDPOINT is set but AZURE_OPENAI_API_KEY is not")
            # Azure's v1 endpoint authenticates with an api-key header
            return openai.OpenAI(base_url=endpoint.rstrip("/"), api_key=key,
                                 default_headers={"api-key": key}, max_retries=RETRIES)
        return openai.OpenAI(max_retries=RETRIES)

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
                                  "max_completion_tokens": max_tokens}
        effort = os.environ.get("PLUMBLINE_REASONING_EFFORT") or os.environ.get(
            "OPENAI_REASONING_EFFORT")
        if effort:
            kwargs["reasoning_effort"] = effort
        if seed is not None:
            kwargs["seed"] = seed
        if tools:
            kwargs["tools"] = [{"type": "function", "function": {
                "name": t.name, "description": t.description, "parameters": t.parameters}}
                for t in tools]
        t0 = time.perf_counter()
        try:
            resp = self.client.chat.completions.create(**kwargs)
        except Exception as exc:  # Azure's prompt filter answers 400 code=content_filter
            if getattr(exc, "code", None) != "content_filter":
                raise
            return Completion(text="", model=kwargs["model"], prompt_tokens=0,
                              completion_tokens=0, tool_calls=[], stop_reason="content_filter",
                              latency_ms=(time.perf_counter() - t0) * 1000)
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
