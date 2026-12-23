"""HTTP API + dashboard host.

Writes require ``Authorization: Bearer $PLUMBLINE_API_KEY`` when that variable
is set. Reads are open, which suits a read-only public demo; put the server
behind your SSO proxy for private data.
"""
from __future__ import annotations

import hmac
import json
import os
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

from fastapi import Depends, FastAPI, HTTPException, Request
from fastapi.middleware.gzip import GZipMiddleware
from fastapi.responses import FileResponse, JSONResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel, Field

from ..evals.dataset import Dataset, Example
from ..stats.online import assign_variant
from . import service
from .db import make_engine, make_session_factory

MAX_BATCH = 5000


class SpanBatch(BaseModel):
    spans: list[dict[str, Any]] = Field(max_length=MAX_BATCH)


class FeedbackIn(BaseModel):
    trace_id: str
    score: float = Field(ge=0, le=1)
    kind: str = "thumbs"
    comment: str | None = Field(default=None, max_length=4000)


class DatasetIn(BaseModel):
    name: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    examples: list[dict[str, Any]]
    description: str | None = None


class FromTraceIn(BaseModel):
    trace_id: str
    expected: dict[str, Any] | None = None
    tags: list[str] = []


class GateIn(BaseModel):
    report: dict[str, Any]
    markdown: str
    title: str | None = None


class ExperimentIn(BaseModel):
    key: str = Field(pattern=r"^[A-Za-z0-9_.-]{1,128}$")
    name: str
    variants: list[dict[str, Any]]
    metric: str = "resolved"
    hypothesis: str | None = None
    mde: float | None = None
    alpha: float = Field(default=0.05, gt=0, lt=0.5)


class EventsIn(BaseModel):
    events: list[dict[str, Any]] = Field(max_length=MAX_BATCH)


def create_app(db_url: str | None = None) -> FastAPI:
    engine = make_engine(db_url)
    Session = make_session_factory(engine)
    api_key = os.environ.get("PLUMBLINE_API_KEY")

    @asynccontextmanager
    async def lifespan(_app):
        yield
        engine.dispose()

    app = FastAPI(title="Plumbline", version="0.1.0", lifespan=lifespan)
    app.add_middleware(GZipMiddleware, minimum_size=1024)

    def db():
        s = Session()
        try:
            yield s
        finally:
            s.close()

    def writer(request: Request):
        if not api_key:
            return
        auth = request.headers.get("authorization", "")
        token = auth[7:] if auth.lower().startswith("bearer ") else ""
        if not hmac.compare_digest(token.encode(), api_key.encode()):
            raise HTTPException(401, "missing or invalid API key")

    @app.get("/healthz")
    def health():
        return {"ok": True}

    # -- traces --------------------------------------------------------------
    @app.post("/v1/spans", dependencies=[Depends(writer)])
    def post_spans(batch: SpanBatch, s=Depends(db)):
        for sp in batch.spans:
            if not sp.get("span_id") or not sp.get("trace_id"):
                raise HTTPException(422, "each span needs span_id and trace_id")
        return service.ingest_spans(s, batch.spans)

    @app.get("/v1/traces")
    def traces(project: str | None = None, status: str | None = None, q: str | None = None,
               prompt_version: str | None = None, include_eval: bool = False,
               limit: int = 50, offset: int = 0, s=Depends(db)):
        return service.list_traces(s, project, status, q, prompt_version, include_eval,
                                   limit, offset)

    @app.get("/v1/traces/{trace_id}")
    def trace(trace_id: str, s=Depends(db)):
        t = service.get_trace(s, trace_id)
        if t is None:
            raise HTTPException(404, "trace not found")
        return t

    @app.post("/v1/feedback", dependencies=[Depends(writer)])
    def feedback(fb: FeedbackIn, s=Depends(db)):
        service.add_feedback(s, fb.trace_id, fb.score, fb.kind, fb.comment)
        return {"ok": True}

    @app.get("/v1/overview")
    def overview(project: str | None = None, hours: int = 24 * 7, s=Depends(db)):
        return service.overview(s, project, hours)

    # -- datasets ------------------------------------------------------------
    @app.get("/v1/datasets")
    def datasets(s=Depends(db)):
        return service.list_datasets(s)

    @app.post("/v1/datasets", dependencies=[Depends(writer)])
    def post_dataset(body: DatasetIn, s=Depends(db)):
        try:
            ds = Dataset(body.name, [Example.from_dict(e) for e in body.examples])
        except ValueError as exc:
            raise HTTPException(422, str(exc))
        return service.save_dataset(s, ds, body.description)

    @app.get("/v1/datasets/{name}")
    def dataset(name: str, version: str | None = None, s=Depends(db)):
        d = service.get_dataset(s, name, version)
        if d is None:
            raise HTTPException(404, "dataset not found")
        return d

    @app.post("/v1/datasets/{name}/from-trace", dependencies=[Depends(writer)])
    def from_trace(name: str, body: FromTraceIn, s=Depends(db)):
        try:
            return service.example_from_trace(s, name, body.trace_id, body.expected, body.tags)
        except KeyError:
            raise HTTPException(404, "trace not found")
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    # -- runs & gates ----------------------------------------------------------
    @app.post("/v1/runs", dependencies=[Depends(writer)])
    def post_run(run: dict[str, Any], s=Depends(db)):
        for k in ("id", "name", "created_at", "dataset", "results"):
            if k not in run:
                raise HTTPException(422, f"run needs {k!r}")
        return service.save_run(s, run)

    @app.get("/v1/runs")
    def runs(limit: int = 100, s=Depends(db)):
        return service.list_runs(s, limit)

    @app.get("/v1/runs/{run_id}")
    def run(run_id: str, s=Depends(db)):
        r = service.get_run(s, run_id)
        if r is None:
            raise HTTPException(404, "run not found")
        return r

    @app.get("/v1/compare")
    def compare(baseline: str, candidate: str, s=Depends(db)):
        r = service.compare_runs(s, baseline, candidate)
        if r is None:
            raise HTTPException(404, "run not found")
        return r

    @app.post("/v1/gates", dependencies=[Depends(writer)])
    def post_gate(body: GateIn, s=Depends(db)):
        return {"id": service.save_gate(s, body.report, body.markdown, body.title)}

    @app.get("/v1/gates")
    def gates(s=Depends(db)):
        return service.list_gates(s)

    @app.get("/v1/gates/{gate_id}")
    def gate(gate_id: int, s=Depends(db)):
        g = service.get_gate(s, gate_id)
        if g is None:
            raise HTTPException(404, "gate not found")
        return g

    # -- experiments -----------------------------------------------------------
    @app.post("/v1/experiments", dependencies=[Depends(writer)])
    def post_experiment(body: ExperimentIn, s=Depends(db)):
        try:
            return service.create_experiment(s, body.key, body.name, body.variants, body.metric,
                                             body.hypothesis, body.mde, body.alpha)
        except ValueError as exc:
            raise HTTPException(409, str(exc))

    @app.get("/v1/experiments")
    def experiments(s=Depends(db)):
        return service.list_experiments(s)

    @app.get("/v1/experiments/{key}")
    def experiment(key: str, s=Depends(db)):
        try:
            return service.analyze_experiment(s, key)
        except KeyError:
            raise HTTPException(404, "experiment not found")

    @app.get("/v1/experiments/{key}/assign")
    def assign(key: str, unit_id: str, s=Depends(db)):
        from .db import ExperimentRow

        exp = s.get(ExperimentRow, key)
        if exp is None:
            raise HTTPException(404, "experiment not found")
        names = [v["name"] for v in exp.variants]
        w = [float(v.get("weight", 1)) for v in exp.variants]
        name = assign_variant(key, unit_id, names, w)
        return next(v for v in exp.variants if v["name"] == name)

    @app.post("/v1/experiments/{key}/events", dependencies=[Depends(writer)])
    def events(key: str, body: EventsIn, s=Depends(db)):
        try:
            return {"recorded": service.record_events(s, key, body.events)}
        except KeyError:
            raise HTTPException(404, "experiment not found")
        except ValueError as exc:
            raise HTTPException(422, str(exc))

    # -- methods (calibration study results) ------------------------------------
    @app.get("/v1/methods")
    def methods():
        p = Path(os.environ.get("PLUMBLINE_CALIBRATION",
                                Path(__file__).resolve().parents[2] / "research" / "results" /
                                "calibration.json"))
        if not p.exists():
            raise HTTPException(404, "run research/calibration.py first")
        return JSONResponse(json.loads(p.read_text(encoding="utf-8")))

    # -- dashboard -------------------------------------------------------------
    dist = Path(os.environ.get("PLUMBLINE_WEB_DIST",
                               Path(__file__).resolve().parents[2] / "web" / "dist"))
    if dist.exists():
        app.mount("/assets", StaticFiles(directory=dist / "assets"), name="assets")

        @app.get("/{path:path}", include_in_schema=False)
        def spa(path: str):
            f = (dist / path).resolve()
            if path and f.is_file() and dist.resolve() in f.parents:
                return FileResponse(f)
            return FileResponse(dist / "index.html")

    return app
