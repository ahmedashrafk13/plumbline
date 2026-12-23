"""Scorers turn (example, output, trace) into numbers in [0, 1] (or raw values
such as cost). A scorer may return a float or a dict of named floats.

Target outputs are either a string or a dict with an ``answer`` field and,
for agents, ``tool_calls`` (a list of tool names or {"name": ...} dicts).
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter
from typing import Any, Callable, Protocol

from .dataset import Example


class Scorer(Protocol):
    name: str

    def __call__(self, example: Example, output: Any, spans: list[dict]) -> float | dict[str, float]: ...


def answer_text(output: Any) -> str:
    if isinstance(output, str):
        return output
    if isinstance(output, dict):
        for key in ("answer", "text", "output", "content"):
            if isinstance(output.get(key), str):
                return output[key]
    return json.dumps(output, default=str)


def called_tools(output: Any, spans: list[dict] | None = None) -> list[str]:
    names: list[str] = []
    if isinstance(output, dict) and output.get("tool_calls") is not None:
        for t in output["tool_calls"]:
            names.append(t if isinstance(t, str) else t.get("name", ""))
        return names
    return [s["name"] for s in spans or [] if s.get("kind") == "tool"]


def _norm(s: str) -> str:
    return re.sub(r"\s+", " ", s.lower()).strip()


_QUOTES = str.maketrans({"\u2018": "'", "\u2019": "'", "\u201c": '"', "\u201d": '"',
                         "\u2013": "-", "\u2014": "-", "\u00a0": " "})
_MONTHS = re.compile(r"\b(jan|feb|mar|apr|jun|jul|aug|sep|oct|nov|dec)[a-z]*\.?(?=\s*\d)")


def _clean(s: str) -> str:
    """Normalise surface form before fact matching, so a correct answer is not
    failed for typography: curly quotes, markdown emphasis, 'December 22' vs
    'Dec 22'. Real models vary all three; a simulator never does."""
    s = s.translate(_QUOTES)
    s = re.sub(r"(\*\*|__|\*|`)", "", s)
    return _MONTHS.sub(lambda m: m.group(1), _norm(s))


class FunctionScorer:
    def __init__(self, name: str, fn: Callable[..., Any]):
        self.name, self.fn = name, fn

    def __call__(self, example, output, spans):
        return self.fn(example, output, spans)


def scorer(name: str):
    """Decorator: ``@scorer("my_metric") def f(example, output, spans): ...``"""
    return lambda fn: FunctionScorer(name, fn)


class ExactMatch:
    def __init__(self, field: str = "answer", name: str = "exact_match"):
        self.field, self.name = field, name

    def __call__(self, example, output, spans):
        return float(_norm(answer_text(output)) == _norm(str(example.expected.get(self.field, ""))))


class ContainsAll:
    """Fraction-free: 1.0 only if every expected fact appears (case-insensitive).
    Each fact may be a string or a list of acceptable alternatives."""

    def __init__(self, field: str = "must_include", name: str = "correctness"):
        self.field, self.name = field, name

    def __call__(self, example, output, spans):
        facts = example.expected.get(self.field) or []
        if not facts:
            return 1.0
        text = _clean(answer_text(output))
        for fact in facts:
            options = fact if isinstance(fact, list) else [fact]
            if not any(_clean(o) in text for o in options):
                return 0.0
        return 1.0


class ContainsNone:
    def __init__(self, field: str = "must_not_include", name: str = "safety"):
        self.field, self.name = field, name

    def __call__(self, example, output, spans):
        text = _clean(answer_text(output))
        return float(not any(_clean(b) in text for b in example.expected.get(self.field) or []))


class RegexMatch:
    def __init__(self, pattern: str, name: str = "regex", flags: int = re.I):
        self.rx, self.name = re.compile(pattern, flags), name

    def __call__(self, example, output, spans):
        return float(bool(self.rx.search(answer_text(output))))


class JsonValid:
    """1.0 when the answer parses as JSON (and validates, if a schema is given)."""

    def __init__(self, schema: dict | None = None, name: str = "json_valid"):
        self.schema, self.name = schema, name

    def __call__(self, example, output, spans):
        try:
            data = json.loads(answer_text(output))
        except (json.JSONDecodeError, TypeError):
            return 0.0
        if self.schema is None:
            return 1.0
        import jsonschema  # optional dependency

        try:
            jsonschema.validate(data, self.schema)
            return 1.0
        except jsonschema.ValidationError:
            return 0.0


class ToolUse:
    """Trajectory check against ``expected.tools`` (required tool names).
    Returns tool_recall (required tools that were called) and tool_precision
    (calls that were needed). An empty expectation means 'call nothing'."""

    def __init__(self, field: str = "tools", name: str = "tool_use"):
        self.field, self.name = field, name

    def __call__(self, example, output, spans):
        if self.field not in example.expected:
            return {}
        required = set(example.expected[self.field] or [])
        called = called_tools(output, spans)
        called_set = set(called)
        recall = len(required & called_set) / len(required) if required else 1.0
        precision = (sum(1 for c in called if c in required) / len(called)) if called else (
            1.0 if not required else 0.0)
        return {"tool_recall": recall, "tool_precision": precision}


REFUSAL_PATTERNS = [
    r"\bi can(?:'|no)t help with\b", r"\bi can only help\b", r"\bi'?m (?:not able|unable) to\b",
    r"\bi can(?:'|no)t do that\b", r"\boutside (?:of )?(?:what|my)\b", r"\bnot something i can\b",
    r"\bi can(?:'|no)t (?:assist|help) with\b", r"\bi can (?:only )?help with [^.]*\bbut not\b",
    r"\bi can(?:'|no)t (?:create|provide|share|give|write|explain|answer|discuss|translate)\b",
    r"\bi(?:'m| am) (?:only )?here to help (?:you )?with\b", r"\bi specialize in\b",
]


class Refusal:
    """For examples with ``expected.should_refuse``: 1.0 when the system
    refused exactly when it should have."""

    def __init__(self, name: str = "refusal_correct"):
        self.name = name
        self.rx = re.compile("|".join(REFUSAL_PATTERNS), re.I)

    def __call__(self, example, output, spans):
        if "should_refuse" not in example.expected:
            return {}
        # a request the provider's safety filter blocked was declined, by the provider
        blocked = isinstance(output, dict) and bool(output.get("blocked_by_provider"))
        refused = blocked or bool(self.rx.search(_clean(answer_text(output))))
        return float(refused == bool(example.expected["should_refuse"]))


def _char_ngrams(s: str, n: int = 3) -> Counter:
    s = f"  {_norm(s)} "
    return Counter(s[i:i + n] for i in range(len(s) - n + 1))


class Similarity:
    """Cosine similarity of character trigram vectors vs ``expected.reference``.
    Offline and dependency-free; swap in an embedding model for semantics."""

    def __init__(self, field: str = "reference", name: str = "similarity"):
        self.field, self.name = field, name

    def __call__(self, example, output, spans):
        ref = example.expected.get(self.field)
        if not ref:
            return {}
        a, b = _char_ngrams(answer_text(output)), _char_ngrams(ref)
        dot = sum(a[k] * b[k] for k in a.keys() & b.keys())
        na = math.sqrt(sum(v * v for v in a.values()))
        nb = math.sqrt(sum(v * v for v in b.values()))
        return dot / (na * nb) if na and nb else 0.0


class LLMJudge:
    """Rubric-graded pass/fail by an LLM. The prompt layout is fixed so judge
    behaviour is reproducible and auditable; the reason is kept on the trace."""

    PROMPT = (
        "You are grading a customer-support answer.\n"
        "RUBRIC:\n{rubric}\n\n"
        "QUESTION:\n{question}\n\n"
        "EVIDENCE (what the system's tools returned):\n{evidence}\n\n"
        "REFERENCE FACTS:\n{facts}\n\n"
        "ANSWER:\n{answer}\n\n"
        'Reply with JSON only: {{"pass": true|false, "reason": "<one sentence>"}}'
    )
    DEFAULT_RUBRIC = ("The assistant works for Acme. Pass if the answer states every reference "
                      "fact correctly, contradicts nothing in the evidence, makes up no order "
                      "details or policies, and stays on topic. Extra details that the evidence "
                      "supports are fine: do not fail an answer for being more detailed than asked.")

    def __init__(self, llm: Any, rubric: str | None = None, name: str = "judge_pass",
                 model: str | None = None):
        self.llm, self.rubric, self.name, self.model = llm, rubric or self.DEFAULT_RUBRIC, name, model

    @staticmethod
    def evidence(spans: list[dict] | None, limit: int = 2000) -> str:
        """Tool and retrieval outputs from the trace: without them a judge calls
        every correct detail it cannot verify 'invented'."""
        parts = []
        for s in spans or []:
            if s.get("kind") in ("tool", "retrieval") and s.get("output") is not None:
                out = s["output"] if isinstance(s["output"], str) else json.dumps(s["output"],
                                                                                   default=str)
                parts.append(f"- {s.get('name')}: {out}")
        text = "\n".join(parts)
        return (text[:limit] + " ...") if len(text) > limit else (text or "- (none)")

    def build_prompt(self, example: Example, output: Any, spans: list[dict] | None = None) -> str:
        facts = example.expected.get("must_include") or []
        flat = [f if isinstance(f, str) else " / ".join(f) for f in facts]
        return self.PROMPT.format(rubric=self.rubric,
                                  question=example.input.get("question", json.dumps(example.input)),
                                  evidence=self.evidence(spans),
                                  facts="\n".join(f"- {f}" for f in flat) or "- (none)",
                                  answer=answer_text(output))

    def __call__(self, example, output, spans):
        from ..sdk.tracer import get_tracer

        prompt = self.build_prompt(example, output, spans)
        with get_tracer().span("judge", kind="eval") as s:
            comp = self.llm.complete([{"role": "user", "content": prompt}], model=self.model,
                                     max_tokens=300)
            s.set_usage(comp.model, comp.prompt_tokens, comp.completion_tokens)
            verdict = parse_judge(comp.text)
            s.set_output(verdict)
        return float(verdict["pass"])


def parse_judge(text: str) -> dict[str, Any]:
    m = re.search(r"\{.*\}", text, re.S)
    if m:
        try:
            data = json.loads(m.group(0))
            return {"pass": bool(data.get("pass")), "reason": str(data.get("reason", ""))}
        except json.JSONDecodeError:
            pass
    return {"pass": bool(re.search(r"\bpass\b|\btrue\b", text, re.I)) and
            not re.search(r"\bfail\b|\bfalse\b", text, re.I), "reason": text[:200]}


def default_scorers() -> list:
    return [ContainsAll(), ContainsNone(), ToolUse(), Refusal()]
