"""Entry points referenced from plumbline.toml."""
from __future__ import annotations

import os

from plumbline.evals.scorers import ContainsAll, ContainsNone, LLMJudge, Refusal, ToolUse
from plumbline.llm import MockLLM, get_llm

from .agent import SupportAgent
from .simulator import judge_behavior


def target(prompt_version: str = "v2", model: str | None = None):
    """Factory: returns the callable the eval runner invokes per example."""
    agent = SupportAgent(prompt_version=os.environ.get("PROMPT_VERSION", prompt_version),
                         model=os.environ.get("AGENT_MODEL", model))

    def run(inp: dict) -> dict:
        return agent.answer(inp["question"], user_id=inp.get("user_id"))

    return run


def judge_llm():
    provider = (os.environ.get("PLUMBLINE_PROVIDER") or "mock").lower()
    if provider == "mock":
        return MockLLM(model="mock-small", behavior=judge_behavior), None
    # A cheaper model grades; the agent model can be anything.
    return get_llm(provider), os.environ.get("PLUMBLINE_JUDGE_MODEL", "claude-sonnet-5-5"
                                              if provider == "anthropic" else None)


def scorers(judge: bool = True):
    out = [ContainsAll(), ContainsNone(), ToolUse(), Refusal()]
    if judge:
        llm, model = judge_llm()
        out.append(LLMJudge(llm, model=model))
    return out
