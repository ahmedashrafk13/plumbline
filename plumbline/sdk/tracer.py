"""Tracing core: spans, context propagation and the ``@trace`` decorator.

A *trace* is a tree of *spans*. Each span records one unit of work in an LLM
system: a chain step, an LLM call, a tool call or a retrieval. Context is kept
in a ``contextvars.ContextVar`` so nesting works across sync code, threads that
copy context, and ``asyncio`` tasks.
"""
from __future__ import annotations

import contextvars
import functools
import inspect
import os
import secrets
import time
import traceback
from dataclasses import dataclass, field
from typing import Any, Callable, Iterator

SPAN_KINDS = ("chain", "llm", "tool", "retrieval", "eval", "other")

_current_span: contextvars.ContextVar["Span | None"] = contextvars.ContextVar(
    "plumbline_current_span", default=None
)


def _new_id(nbytes: int) -> str:
    return secrets.token_hex(nbytes)


def _safe(value: Any, depth: int = 0) -> Any:
    """Convert arbitrary Python values to JSON-safe data, bounded in size."""
    if depth > 6:
        return repr(value)[:200]
    if value is None or isinstance(value, (bool, int, float)):
        return value
    if isinstance(value, str):
        return value if len(value) <= 20_000 else value[:20_000] + "...[truncated]"
    if isinstance(value, dict):
        return {str(k): _safe(v, depth + 1) for k, v in list(value.items())[:200]}
    if isinstance(value, (list, tuple, set)):
        return [_safe(v, depth + 1) for v in list(value)[:200]]
    if hasattr(value, "model_dump"):
        return _safe(value.model_dump(), depth + 1)
    if hasattr(value, "__dict__"):
        return _safe(vars(value), depth + 1)
    return repr(value)[:2000]


@dataclass
class Span:
    name: str
    kind: str = "chain"
    trace_id: str = field(default_factory=lambda: _new_id(16))
    span_id: str = field(default_factory=lambda: _new_id(8))
    parent_id: str | None = None
    project: str = "default"
    start_ns: int = field(default_factory=time.time_ns)
    end_ns: int | None = None
    input: Any = None
    output: Any = None
    status: str = "ok"
    error: str | None = None
    attributes: dict[str, Any] = field(default_factory=dict)
    model: str | None = None
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    cost_usd: float | None = None
    _token: contextvars.Token | None = field(default=None, repr=False)

    # -- mutation helpers -------------------------------------------------
    def set_input(self, value: Any) -> "Span":
        self.input = _safe(value)
        return self

    def set_output(self, value: Any) -> "Span":
        self.output = _safe(value)
        return self

    def set_attribute(self, key: str, value: Any) -> "Span":
        self.attributes[key] = _safe(value)
        return self

    def set_usage(self, model: str, prompt_tokens: int, completion_tokens: int,
                  cost_usd: float | None = None) -> "Span":
        from .pricing import estimate_cost

        self.model = model
        self.prompt_tokens = int(prompt_tokens)
        self.completion_tokens = int(completion_tokens)
        self.cost_usd = cost_usd if cost_usd is not None else estimate_cost(
            model, prompt_tokens, completion_tokens)
        return self

    def record_error(self, exc: BaseException) -> None:
        self.status = "error"
        self.error = "".join(traceback.format_exception_only(type(exc), exc)).strip()

    @property
    def duration_ms(self) -> float | None:
        if self.end_ns is None:
            return None
        return (self.end_ns - self.start_ns) / 1e6

    def to_dict(self) -> dict[str, Any]:
        return {
            "trace_id": self.trace_id,
            "span_id": self.span_id,
            "parent_id": self.parent_id,
            "project": self.project,
            "name": self.name,
            "kind": self.kind,
            "start_ns": self.start_ns,
            "end_ns": self.end_ns,
            "input": self.input,
            "output": self.output,
            "status": self.status,
            "error": self.error,
            "attributes": self.attributes,
            "model": self.model,
            "prompt_tokens": self.prompt_tokens,
            "completion_tokens": self.completion_tokens,
            "cost_usd": self.cost_usd,
        }


class Tracer:
    """Creates spans and hands finished ones to an exporter."""

    def __init__(self, project: str = "default", exporter: Any = None,
                 release: str | None = None, sample_rate: float = 1.0):
        from .exporters import NoopExporter

        self.project = project
        self.exporter = exporter or NoopExporter()
        self.release = release or os.environ.get("PLUMBLINE_RELEASE")
        if not 0.0 <= sample_rate <= 1.0:
            raise ValueError("sample_rate must be in [0, 1]")
        self.sample_rate = sample_rate

    def _sampled(self, trace_id: str) -> bool:
        # Head-based, deterministic by trace id: a trace is kept or dropped whole.
        if self.sample_rate >= 1.0:
            return True
        return int(trace_id[:8], 16) / 0xFFFFFFFF < self.sample_rate

    def start_span(self, name: str, kind: str = "chain", **attrs: Any) -> Span:
        if kind not in SPAN_KINDS:
            raise ValueError(f"unknown span kind {kind!r}; expected one of {SPAN_KINDS}")
        parent = _current_span.get()
        span = Span(name=name, kind=kind, project=self.project)
        if parent is not None:
            span.trace_id = parent.trace_id
            span.parent_id = parent.span_id
            if "_sampled" in parent.attributes:
                span.attributes["_sampled"] = parent.attributes["_sampled"]
        else:
            span.attributes["_sampled"] = self._sampled(span.trace_id)
            if self.release:
                span.attributes["release"] = self.release
        for k, v in attrs.items():
            span.set_attribute(k, v)
        span._token = _current_span.set(span)
        return span

    def end_span(self, span: Span) -> None:
        span.end_ns = time.time_ns()
        if span._token is not None:
            try:
                _current_span.reset(span._token)
            except ValueError:  # ended in a different context (e.g. another task)
                _current_span.set(None)
            span._token = None
        sampled = span.attributes.pop("_sampled", True)
        if sampled:
            self.exporter.export(span.to_dict())

    def span(self, name: str, kind: str = "chain", **attrs: Any) -> "_SpanContext":
        return _SpanContext(self, name, kind, attrs)

    def flush(self) -> None:
        if hasattr(self.exporter, "flush"):
            self.exporter.flush()


class _SpanContext:
    def __init__(self, tracer: Tracer, name: str, kind: str, attrs: dict[str, Any]):
        self.tracer, self.name, self.kind, self.attrs = tracer, name, kind, attrs
        self.span: Span | None = None

    def __enter__(self) -> Span:
        self.span = self.tracer.start_span(self.name, self.kind, **self.attrs)
        return self.span

    def __exit__(self, exc_type, exc, tb) -> bool:
        assert self.span is not None
        if exc is not None:
            self.span.record_error(exc)
        self.tracer.end_span(self.span)
        return False

    async def __aenter__(self) -> Span:
        return self.__enter__()

    async def __aexit__(self, exc_type, exc, tb) -> bool:
        return self.__exit__(exc_type, exc, tb)


# -- module-level default tracer --------------------------------------------
_default_tracer = Tracer()


def configure(project: str = "default", exporter: Any = None, endpoint: str | None = None,
              release: str | None = None, sample_rate: float = 1.0,
              api_key: str | None = None) -> Tracer:
    """Configure the global tracer. ``endpoint`` sends spans to a Plumbline server."""
    from .exporters import HttpExporter

    global _default_tracer
    if exporter is None and endpoint:
        exporter = HttpExporter(endpoint, api_key=api_key)
    old = _default_tracer
    _default_tracer = Tracer(project=project, exporter=exporter, release=release,
                             sample_rate=sample_rate)
    old.flush()
    return _default_tracer


def get_tracer() -> Tracer:
    return _default_tracer


def current_span() -> Span | None:
    return _current_span.get()


def span(name: str, kind: str = "chain", **attrs: Any) -> _SpanContext:
    """Context manager: ``with span("retrieve", kind="retrieval") as s: ...``"""
    return _default_tracer.span(name, kind, **attrs)


def _bind_args(fn: Callable, args: tuple, kwargs: dict) -> dict[str, Any]:
    try:
        bound = inspect.signature(fn).bind_partial(*args, **kwargs)
        data = dict(bound.arguments)
        data.pop("self", None)
        data.pop("cls", None)
        return data
    except (TypeError, ValueError):
        return {"args": list(args), "kwargs": kwargs}


def trace(name: str | Callable | None = None, kind: str = "chain",
          capture_input: bool = True, capture_output: bool = True) -> Any:
    """Decorator that records a function call as a span (sync, async, generators)."""

    def decorate(fn: Callable) -> Callable:
        span_name = name if isinstance(name, str) else fn.__qualname__

        if inspect.iscoroutinefunction(fn):
            @functools.wraps(fn)
            async def async_wrapper(*args, **kwargs):
                tracer = get_tracer()
                s = tracer.start_span(span_name, kind)
                if capture_input:
                    s.set_input(_bind_args(fn, args, kwargs))
                try:
                    result = await fn(*args, **kwargs)
                    if capture_output:
                        s.set_output(result)
                    return result
                except BaseException as exc:
                    s.record_error(exc)
                    raise
                finally:
                    tracer.end_span(s)
            return async_wrapper

        if inspect.isgeneratorfunction(fn):
            @functools.wraps(fn)
            def gen_wrapper(*args, **kwargs) -> Iterator:
                tracer = get_tracer()
                s = tracer.start_span(span_name, kind)
                if capture_input:
                    s.set_input(_bind_args(fn, args, kwargs))
                chunks = []
                try:
                    for item in fn(*args, **kwargs):
                        chunks.append(item)
                        yield item
                    if capture_output:
                        s.set_output(chunks if not all(isinstance(c, str) for c in chunks)
                                     else "".join(chunks))
                except BaseException as exc:
                    s.record_error(exc)
                    raise
                finally:
                    tracer.end_span(s)
            return gen_wrapper

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            tracer = get_tracer()
            s = tracer.start_span(span_name, kind)
            if capture_input:
                s.set_input(_bind_args(fn, args, kwargs))
            try:
                result = fn(*args, **kwargs)
                if capture_output:
                    s.set_output(result)
                return result
            except BaseException as exc:
                s.record_error(exc)
                raise
            finally:
                tracer.end_span(s)
        return wrapper

    if callable(name):  # used as bare @trace
        return decorate(name)
    return decorate
