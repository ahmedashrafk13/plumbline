"""Deterministic offline LLM.

``MockLLM`` lets the whole platform (tracing, evals, CI gates, experiments)
run with no API key and no network, reproducibly. It delegates the actual
"thinking" to a *behavior* callable. Every random decision is drawn from a
hash of (seed, model, system prompt, conversation, salt), so a given input
always produces the same output, while different seeds give independent draws
(which is what repeated eval runs need).
"""
from __future__ import annotations

import hashlib
import json
from typing import Any, Callable

from .base import Completion, Tool, ToolCall



def approx_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class Dice:
    """Deterministic uniform draws keyed by context + salt."""

    def __init__(self, *context: Any):
        self.key = json.dumps(context, sort_keys=True, default=str)

    def u(self, salt: str) -> float:
        h = hashlib.sha256((self.key + "|" + salt).encode()).digest()
        return int.from_bytes(h[:8], "big") / 2**64

    def chance(self, p: float, salt: str) -> bool:
        return self.u(salt) < p

    def pick(self, options: list, salt: str):
        return options[int(self.u(salt) * len(options)) % len(options)]


Behavior = Callable[..., dict[str, Any]]


def echo_behavior(*, system, messages, tools, model, dice: Dice) -> dict[str, Any]:
    last = next((m for m in reversed(messages) if m["role"] == "user"), {"content": ""})
    return {"text": f"Echo: {last['content']}"}


class MockLLM:
    name = "mock"

    # Simulated serving characteristics per model size.
    PROFILES = {
        "mock-large": {"base_ms": 420.0, "ms_per_token": 18.0},
        "mock-small": {"base_ms": 160.0, "ms_per_token": 6.0},
    }

    def __init__(self, model: str = "mock-large", behavior: Behavior | None = None):
        self.model = model
        self.behavior = behavior or echo_behavior

    def complete(self, messages, *, system=None, tools=None, model=None,
                 max_tokens=2048, seed=None) -> Completion:
        from ..sdk.context import current_seed

        model = model or self.model
        if seed is None:
            seed = current_seed()
        convo = [{k: (v if k != "tool_calls" else [vars(t) for t in v or []])
                  for k, v in m.items() if k != "_native"} for m in messages]
        dice = Dice(seed or 0, model, system, convo)
        result = self.behavior(system=system or "", messages=messages, tools=tools or [],
                               model=model, dice=dice)
        # ids derive from the conversation hash, never from a global counter, so
        # concurrent runs stay reproducible (ids feed into the next turn's dice)
        calls = [ToolCall(id=f"call_{int(dice.u(f'id{i}') * 16**10):010x}", name=c["name"],
                          arguments=c["arguments"])
                 for i, c in enumerate(result.get("tool_calls", []))]
        text = result.get("text", "")
        prompt_text = (system or "") + json.dumps(convo, default=str) + json.dumps(
            [t.name for t in tools or []])
        out_tokens = min(max_tokens, approx_tokens(text) + 12 * len(calls))
        prof = self.PROFILES.get(model, self.PROFILES["mock-large"])
        jitter = 0.75 + 0.5 * dice.u("latency")
        latency = (prof["base_ms"] + prof["ms_per_token"] * out_tokens) * jitter
        return Completion(text=text, model=model, prompt_tokens=approx_tokens(prompt_text),
                          completion_tokens=out_tokens, tool_calls=calls,
                          stop_reason="tool_use" if calls else "end_turn", latency_ms=latency)


__all__ = ["MockLLM", "Dice", "approx_tokens", "Tool"]
