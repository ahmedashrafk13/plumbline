"""Runs a target over a dataset, traces every example, scores it, and records
operational metrics (latency, cost, tokens, errors) next to quality ones."""
from __future__ import annotations

import contextvars
import json
import os
import subprocess
import time
import uuid
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Callable

import numpy as np

from ..sdk import tracer as tracer_mod
from ..sdk.context import eval_seed
from ..sdk.exporters import MemoryExporter
from .dataset import Dataset, Example

OPERATIONAL = ("latency_ms", "cost_usd", "total_tokens", "llm_calls", "error")


class _Tee:
    def __init__(self, *exporters):
        self.exporters = exporters

    def export(self, span):
        for e in self.exporters:
            e.export(span)

    def flush(self):
        for e in self.exporters:
            if hasattr(e, "flush"):
                e.flush()


def git_sha() -> str | None:
    sha = os.environ.get("GITHUB_SHA")
    if sha:
        return sha
    try:
        return subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                              timeout=5).stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


@dataclass
class EvalRun:
    id: str
    name: str
    created_at: float
    dataset: dict[str, Any]
    metadata: dict[str, Any]
    results: list[dict[str, Any]]
    spans: list[dict[str, Any]] = field(default_factory=list, repr=False)

    # -- aggregation -----------------------------------------------------
    def metrics(self) -> list[str]:
        names: set[str] = set()
        for r in self.results:
            names.update(r["scores"].keys())
        return sorted(names)

    def per_example(self, metric: str) -> dict[str, float]:
        """Mean over repeats per example (examples missing the metric are skipped)."""
        acc: dict[str, list[float]] = {}
        for r in self.results:
            v = r["scores"].get(metric)
            if v is not None:
                acc.setdefault(r["example_id"], []).append(float(v))
        return {k: sum(v) / len(v) for k, v in acc.items()}

    def summary(self) -> dict[str, dict[str, float]]:
        out = {}
        for m in self.metrics():
            vals = np.array(list(self.per_example(m).values()))
            if vals.size == 0:
                continue
            out[m] = {"mean": float(vals.mean()), "n": int(vals.size)}
            if m in ("latency_ms", "cost_usd", "total_tokens"):
                out[m]["p50"] = float(np.percentile(vals, 50))
                out[m]["p95"] = float(np.percentile(vals, 95))
        return out

    def by_tag(self, metric: str, examples: dict[str, Example]) -> dict[str, float]:
        acc: dict[str, list[float]] = {}
        for eid, v in self.per_example(metric).items():
            for t in examples[eid].tags if eid in examples else []:
                acc.setdefault(t, []).append(v)
        return {t: float(np.mean(v)) for t, v in sorted(acc.items())}

    # -- persistence -----------------------------------------------------
    def to_dict(self, include_spans: bool = False) -> dict[str, Any]:
        d = {"id": self.id, "name": self.name, "created_at": self.created_at,
             "dataset": self.dataset, "metadata": self.metadata, "summary": self.summary(),
             "results": self.results}
        if include_spans:
            d["spans"] = self.spans
        return d

    def save(self, path: str | Path, include_spans: bool = False) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_dict(include_spans), indent=1, default=str),
                        encoding="utf-8")
        return path

    @classmethod
    def load(cls, path: str | Path) -> "EvalRun":
        d = json.loads(Path(path).read_text(encoding="utf-8"))
        return cls(id=d["id"], name=d["name"], created_at=d["created_at"], dataset=d["dataset"],
                   metadata=d.get("metadata", {}), results=d["results"],
                   spans=d.get("spans", []))


def _operational(trace_spans: list[dict], root: dict) -> dict[str, float]:
    llm = [s for s in trace_spans if s["kind"] == "llm"]
    root_ms = (root["end_ns"] - root["start_ns"]) / 1e6
    llm_wall = sum((s["end_ns"] - s["start_ns"]) / 1e6 for s in llm)
    llm_reported = sum(float(s["attributes"].get("latency_ms", 0.0)) for s in llm)
    # Simulated providers report latency they did not spend; real ones report
    # their wall time, so this equals root wall time for real providers.
    latency = max(0.0, root_ms - llm_wall) + llm_reported
    cost = sum(s.get("cost_usd") or 0.0 for s in trace_spans)
    tokens = sum((s.get("prompt_tokens") or 0) + (s.get("completion_tokens") or 0) for s in llm)
    return {"latency_ms": round(latency, 3), "cost_usd": cost, "total_tokens": float(tokens),
            "llm_calls": float(len(llm))}


def run_eval(target: Callable[[dict[str, Any]], Any], dataset: Dataset, scorers: list,
             *, name: str = "eval", repeats: int = 1, concurrency: int = 8,
             metadata: dict[str, Any] | None = None, progress: bool = False) -> EvalRun:
    if repeats < 1:
        raise ValueError("repeats must be >= 1")
    run_id = uuid.uuid4().hex[:12]
    capture = MemoryExporter()
    outer = tracer_mod.get_tracer()
    project = outer.project if outer.project != "default" else "evals"
    run_tracer = tracer_mod.Tracer(project=project, exporter=_Tee(capture, outer.exporter),
                                   release=outer.release)
    jobs = [(ex, k) for ex in dataset for k in range(repeats)]

    def one(ex: Example, k: int) -> dict[str, Any]:
        eval_seed.set(k)
        root = run_tracer.start_span("eval.example", kind="chain", run_id=run_id,
                                     example_id=ex.id, repeat=k, run_name=name)
        root.set_input(ex.input)
        output, err = None, None
        try:
            output = target(ex.input)
            root.set_output(output)
        except Exception as exc:  # a crashing example is a scored failure, not a crash
            root.record_error(exc)
            err = root.error
        finally:
            run_tracer.end_span(root)
        return {"example": ex, "repeat": k, "output": output, "error": err,
                "trace_id": root.trace_id}

    prev = tracer_mod._default_tracer
    tracer_mod._default_tracer = run_tracer  # so @trace / TracedLLM inside target record here
    try:
        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            futures = [pool.submit(contextvars.copy_context().run, one, ex, k) for ex, k in jobs]
            raw = []
            for i, f in enumerate(futures, 1):
                raw.append(f.result())
                if progress and i % 50 == 0:
                    print(f"  {i}/{len(jobs)} examples")
        traces = capture.traces()

        def score(item: dict[str, Any]) -> dict[str, Any]:
            ex, out = item["example"], item["output"]
            tspans = traces.get(item["trace_id"], [])
            root = next(s for s in tspans if s["parent_id"] is None)
            # operational metrics come from the system's own spans only, so the
            # judge's tokens never count toward the candidate's cost
            scores: dict[str, float] = _operational(tspans, root)
            scores["error"] = 1.0 if item["error"] else 0.0
            if item["error"] is None and scorers:
                eval_seed.set(item["repeat"])
                # LLM-judge calls get their own eval trace, linked by run and example
                sroot = run_tracer.start_span("eval.score", kind="chain", run_id=run_id,
                                              example_id=ex.id, repeat=item["repeat"],
                                              scored_trace=item["trace_id"])
                try:
                    for sc in scorers:
                        val = sc(ex, out, tspans)
                        if isinstance(val, dict):
                            scores.update({k: float(v) for k, v in val.items()})
                        elif val is not None:
                            scores[sc.name] = float(val)
                finally:
                    run_tracer.end_span(sroot)
            return {"example_id": ex.id, "repeat": item["repeat"], "output": out,
                    "error": item["error"], "trace_id": item["trace_id"],
                    "scores": scores, "tags": ex.tags}

        with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
            results = list(pool.map(lambda it: contextvars.copy_context().run(score, it), raw))
        # A crashed example fails every quality metric (otherwise crashes would
        # silently drop out of the averages and *improve* them).
        quality = {m for r in results if r["error"] is None for m in r["scores"]} - set(OPERATIONAL)
        for r in results:
            if r["error"] is not None:
                for m in quality:
                    r["scores"].setdefault(m, 0.0)
    finally:
        tracer_mod._default_tracer = prev
        run_tracer.flush()
    meta = {"git_sha": git_sha(), "repeats": repeats, **(metadata or {})}
    return EvalRun(id=run_id, name=name, created_at=time.time(),
                   dataset={"name": dataset.name, "version": dataset.version, "n": len(dataset)},
                   metadata=meta, results=results, spans=capture.spans)
