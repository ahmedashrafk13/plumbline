"""Server logic, independent of HTTP so the static demo export can reuse it."""
from __future__ import annotations

import json
import math
import os
import time
from typing import Any

import numpy as np
from sqlalchemy import func, insert, select
from sqlalchemy.orm import Session

from ..evals.dataset import Dataset, Example
from ..evals.runner import EvalRun
from ..gate.gate import MetricRule, evaluate_gate
from ..sdk.redact import redact
from ..stats.online import (arm_stats, default_tau, msprt, srm_pvalue, two_prop_sample_size,
                            welch_test)
from .db import (DatasetItemRow, DatasetRow, ExperimentEventRow, ExperimentRow, FeedbackRow,
                 GateRow, RunResultRow, RunRow, SpanRow, TraceRow)

LOWER_IS_BETTER = {"latency_ms", "cost_usd", "total_tokens", "llm_calls", "error"}
REDACT = os.environ.get("PLUMBLINE_REDACT", "1") != "0"


def _preview(v: Any, keys=("question", "answer", "text", "content")) -> str | None:
    if v is None:
        return None
    if isinstance(v, dict):
        for k in keys:
            if isinstance(v.get(k), str):
                return v[k][:300]
    s = v if isinstance(v, str) else json.dumps(v, default=str)
    return s[:300]


# ---------------------------------------------------------------- ingest ----
def ingest_spans(db: Session, spans: list[dict[str, Any]]) -> dict[str, int]:
    if not spans:
        return {"accepted": 0, "duplicates": 0}
    ids = [s["span_id"] for s in spans]
    existing: set[str] = set()
    for i in range(0, len(ids), 500):  # stay under SQL parameter limits
        existing.update(db.scalars(select(SpanRow.span_id).where(
            SpanRow.span_id.in_(ids[i:i + 500]))))
    accepted = 0
    traces: dict[str, TraceRow] = {}
    tids = sorted({s["trace_id"] for s in spans})
    for i in range(0, len(tids), 500):
        for t in db.scalars(select(TraceRow).where(TraceRow.trace_id.in_(tids[i:i + 500]))):
            traces[t.trace_id] = t
    rows: list[dict[str, Any]] = []
    for s in spans:
        if s["span_id"] in existing:
            continue
        existing.add(s["span_id"])
        attrs = s.get("attributes") or {}
        inp, out = s.get("input"), s.get("output")
        if REDACT:
            inp, out, attrs = redact(inp), redact(out), redact(attrs)
        rows.append(dict(span_id=s["span_id"], trace_id=s["trace_id"],
                         parent_id=s.get("parent_id"), project=s.get("project") or "default",
                         name=s.get("name"), kind=s.get("kind"), start_ns=s.get("start_ns"),
                         end_ns=s.get("end_ns"), status=s.get("status") or "ok",
                         error=s.get("error"), model=s.get("model"),
                         prompt_tokens=s.get("prompt_tokens"),
                         completion_tokens=s.get("completion_tokens"),
                         cost_usd=s.get("cost_usd"), input=inp, output=out, attributes=attrs))
        accepted += 1
        tid = s["trace_id"]
        t = traces.get(tid)
        if t is None:
            t = TraceRow(trace_id=tid, project=s.get("project") or "default", span_count=0,
                         llm_calls=0, total_tokens=0, cost_usd=0.0, llm_latency_ms=0.0,
                         status="ok")
            db.add(t)
        traces[tid] = t
        t.span_count = (t.span_count or 0) + 1
        t.cost_usd = (t.cost_usd or 0.0) + (s.get("cost_usd") or 0.0)
        if s.get("kind") == "llm":
            t.llm_calls = (t.llm_calls or 0) + 1
            t.total_tokens = (t.total_tokens or 0) + (s.get("prompt_tokens") or 0) + (
                s.get("completion_tokens") or 0)
            t.llm_latency_ms = (t.llm_latency_ms or 0.0) + float(attrs.get("latency_ms") or 0.0)
        if s.get("status") == "error":
            t.status = "error"
        if attrs.get("prompt_version"):
            t.prompt_version = str(attrs["prompt_version"])
        if attrs.get("user_id"):
            t.user_id = str(attrs["user_id"])
        if not s.get("parent_id"):
            t.name = s.get("name")
            t.start_ns = s.get("start_ns")
            if s.get("end_ns") and s.get("start_ns"):
                t.duration_ms = (s["end_ns"] - s["start_ns"]) / 1e6
            t.input_preview = _preview(inp)
            t.output_preview = _preview(out)
            t.release = attrs.get("release")
            t.is_eval = str(s.get("name") or "").startswith("eval.")
    if rows:
        db.execute(insert(SpanRow), rows)  # one executemany instead of ORM unit-of-work
    db.commit()
    return {"accepted": accepted, "duplicates": len(spans) - accepted}


def add_feedback(db: Session, trace_id: str, score: float, kind: str = "thumbs",
                 comment: str | None = None, ts_ns: int | None = None,
                 commit: bool = True) -> None:
    db.add(FeedbackRow(trace_id=trace_id, score=float(score), kind=kind, comment=comment,
                       created_ns=ts_ns or time.time_ns()))
    t = db.get(TraceRow, trace_id)
    if t is not None:
        t.feedback = float(score)
    if commit:
        db.commit()


# ---------------------------------------------------------------- traces ----
def trace_dict(t: TraceRow) -> dict[str, Any]:
    return {c.name: getattr(t, c.name) for c in TraceRow.__table__.columns}


def list_traces(db: Session, project: str | None = None, status: str | None = None,
                q: str | None = None, prompt_version: str | None = None,
                include_eval: bool = False, limit: int = 50, offset: int = 0) -> dict[str, Any]:
    stmt = select(TraceRow)
    if project:
        stmt = stmt.where(TraceRow.project == project)
    if status:
        stmt = stmt.where(TraceRow.status == status)
    if prompt_version:
        stmt = stmt.where(TraceRow.prompt_version == prompt_version)
    if not include_eval:
        stmt = stmt.where(TraceRow.is_eval.is_(False))
    if q:
        like = f"%{q}%"
        stmt = stmt.where(TraceRow.input_preview.ilike(like) | TraceRow.output_preview.ilike(like)
                          | (TraceRow.trace_id == q))
    total = db.scalar(select(func.count()).select_from(stmt.subquery()))
    rows = db.scalars(stmt.order_by(TraceRow.start_ns.desc()).limit(min(limit, 500))
                      .offset(offset)).all()
    return {"total": total, "items": [trace_dict(t) for t in rows]}


def get_trace(db: Session, trace_id: str) -> dict[str, Any] | None:
    t = db.get(TraceRow, trace_id)
    spans = db.scalars(select(SpanRow).where(SpanRow.trace_id == trace_id)
                       .order_by(SpanRow.start_ns)).all()
    if t is None and not spans:
        return None
    fb = db.scalars(select(FeedbackRow).where(FeedbackRow.trace_id == trace_id)).all()
    return {"trace": trace_dict(t) if t else None,
            "spans": [{c.name: getattr(s, c.name) for c in SpanRow.__table__.columns if c.name != "id"}
                      for s in spans],
            "feedback": [{"score": f.score, "kind": f.kind, "comment": f.comment,
                          "created_ns": f.created_ns} for f in fb]}


def overview(db: Session, project: str | None = None, hours: int = 24 * 7,
             now_ns: int | None = None) -> dict[str, Any]:
    now_ns = now_ns or time.time_ns()
    start = now_ns - hours * 3600 * 10**9
    stmt = select(TraceRow.start_ns, TraceRow.duration_ms, TraceRow.status, TraceRow.cost_usd,
                  TraceRow.total_tokens, TraceRow.prompt_version, TraceRow.feedback).where(
        TraceRow.start_ns >= start, TraceRow.is_eval.is_(False))
    if project:
        stmt = stmt.where(TraceRow.project == project)
    rows = db.execute(stmt).all()
    if not rows:
        return {"totals": {"traces": 0}, "series": [], "by_prompt_version": [], "models": [],
                "window_hours": hours}
    ts = np.array([r[0] for r in rows], dtype=np.int64)
    dur = np.array([r[1] or 0.0 for r in rows])
    err = np.array([r[2] == "error" for r in rows])
    cost = np.array([r[3] or 0.0 for r in rows])
    tok = np.array([r[4] or 0 for r in rows])
    fb = np.array([np.nan if r[6] is None else r[6] for r in rows])
    pv = np.array([r[5] or "unknown" for r in rows])

    def kpis(mask) -> dict[str, Any]:
        n = int(mask.sum())
        f = fb[mask]
        f = f[~np.isnan(f)]
        return {"traces": n, "error_rate": float(err[mask].mean()) if n else 0.0,
                "p50_ms": float(np.percentile(dur[mask], 50)) if n else 0.0,
                "p95_ms": float(np.percentile(dur[mask], 95)) if n else 0.0,
                "cost_usd": float(cost[mask].sum()),
                "cost_per_trace": float(cost[mask].mean()) if n else 0.0,
                "tokens_per_trace": float(tok[mask].mean()) if n else 0.0,
                "feedback_n": int(f.size),
                "positive_feedback_rate": float(f.mean()) if f.size else None}

    bucket_h = 1 if hours <= 48 else 6 if hours <= 24 * 8 else 24
    bucket_ns = bucket_h * 3600 * 10**9
    b0 = (start // bucket_ns) * bucket_ns
    idx = (ts - b0) // bucket_ns
    series = []
    for i in range(int((now_ns - b0) // bucket_ns) + 1):
        m = idx == i
        k = kpis(m) if m.any() else {"traces": 0, "error_rate": 0.0, "p50_ms": None,
                                     "p95_ms": None, "cost_usd": 0.0,
                                     "positive_feedback_rate": None}
        series.append({"t_ns": int(b0 + i * bucket_ns), "traces": k["traces"],
                       "error_rate": k["error_rate"], "p50_ms": k["p50_ms"],
                       "p95_ms": k["p95_ms"], "cost_usd": k["cost_usd"],
                       "positive_feedback_rate": k["positive_feedback_rate"]})
    by_pv = [{"prompt_version": v, **kpis(pv == v)} for v in sorted(set(pv.tolist()))]
    mstmt = select(SpanRow.model, func.count(), func.sum(SpanRow.cost_usd),
                   func.sum(SpanRow.prompt_tokens), func.sum(SpanRow.completion_tokens)).where(
        SpanRow.kind == "llm", SpanRow.start_ns >= start,
        SpanRow.trace_id.in_(select(TraceRow.trace_id).where(TraceRow.is_eval.is_(False))))
    if project:
        mstmt = mstmt.where(SpanRow.project == project)
    mstmt = mstmt.group_by(SpanRow.model)
    models = [{"model": m or "unknown", "calls": int(c), "cost_usd": float(s or 0),
               "prompt_tokens": int(p or 0), "completion_tokens": int(o or 0)}
              for m, c, s, p, o in db.execute(mstmt).all()]
    return {"totals": kpis(np.ones(len(rows), dtype=bool)), "series": series,
            "bucket_hours": bucket_h, "by_prompt_version": by_pv, "models": models,
            "window_hours": hours}


# -------------------------------------------------------------- datasets ----
def save_dataset(db: Session, ds: Dataset, description: str | None = None) -> dict[str, Any]:
    existing = db.scalars(select(DatasetRow).where(DatasetRow.name == ds.name,
                                                   DatasetRow.version == ds.version)).first()
    if existing:
        return dataset_dict(existing)
    row = DatasetRow(name=ds.name, version=ds.version, created_ns=time.time_ns(), n=len(ds),
                     tag_counts=ds.tag_counts(), description=description)
    db.add(row)
    db.flush()
    for e in ds:
        db.add(DatasetItemRow(dataset_id=row.id, example_id=e.id, data=e.to_dict()))
    db.commit()
    return dataset_dict(row)


def dataset_dict(r: DatasetRow) -> dict[str, Any]:
    return {"id": r.id, "name": r.name, "version": r.version, "created_ns": r.created_ns,
            "n": r.n, "tag_counts": r.tag_counts, "description": r.description}


def list_datasets(db: Session) -> list[dict[str, Any]]:
    rows = db.scalars(select(DatasetRow).order_by(DatasetRow.created_ns.desc())).all()
    return [dataset_dict(r) for r in rows]


def get_dataset(db: Session, name: str, version: str | None = None) -> dict[str, Any] | None:
    stmt = select(DatasetRow).where(DatasetRow.name == name)
    if version:
        stmt = stmt.where(DatasetRow.version == version)
    row = db.scalars(stmt.order_by(DatasetRow.created_ns.desc())).first()
    if row is None:
        return None
    items = db.scalars(select(DatasetItemRow).where(DatasetItemRow.dataset_id == row.id)).all()
    versions = db.scalars(select(DatasetRow).where(DatasetRow.name == name)
                          .order_by(DatasetRow.created_ns.desc())).all()
    return {**dataset_dict(row), "items": [i.data for i in items],
            "versions": [dataset_dict(v) for v in versions]}


def example_from_trace(db: Session, name: str, trace_id: str,
                       expected: dict[str, Any] | None, tags: list[str]) -> dict[str, Any]:
    """Promote a production trace into the golden set as a new dataset version."""
    tr = get_trace(db, trace_id)
    if tr is None:
        raise KeyError(trace_id)
    root = next((s for s in tr["spans"] if not s["parent_id"]), tr["spans"][0])
    inp = root["input"] or {}
    if isinstance(inp, dict) and "question" not in inp:
        q = inp.get("question") or _preview(inp)
        inp = {"question": q}
    current = get_dataset(db, name)
    items = [Example.from_dict(i) for i in (current["items"] if current else [])]
    new = Example(id=f"trace-{trace_id[:12]}", input=inp, expected=expected or {},
                  tags=tags or ["from_production"],
                  metadata={"source_trace": trace_id, "added_ns": time.time_ns()})
    if any(e.id == new.id for e in items):
        raise ValueError("trace already in dataset")
    return save_dataset(db, Dataset(name, items + [new]),
                        description=f"added {new.id} from production trace")


# ------------------------------------------------------------------ runs ----
def save_run(db: Session, run: dict[str, Any]) -> dict[str, Any]:
    if db.get(RunRow, run["id"]) is not None:
        return {"id": run["id"], "duplicate": True}
    r = EvalRun(id=run["id"], name=run["name"], created_at=run["created_at"],
                dataset=run["dataset"], metadata=run.get("metadata", {}), results=run["results"])
    db.add(RunRow(id=r.id, name=r.name, created_ns=int(r.created_at * 1e9),
                  dataset_name=r.dataset.get("name"), dataset_version=r.dataset.get("version"),
                  git_sha=r.metadata.get("git_sha"), meta=r.metadata, summary=r.summary()))
    db.flush()  # parent row first (no ORM relationship to order the inserts)
    for res in r.results:
        db.add(RunResultRow(run_id=r.id, example_id=res["example_id"], repeat=res["repeat"],
                            scores=res["scores"], output=res.get("output"), error=res.get("error"),
                            trace_id=res.get("trace_id"), tags=res.get("tags") or []))
    db.commit()
    return {"id": r.id, "duplicate": False}


def run_dict(r: RunRow) -> dict[str, Any]:
    return {"id": r.id, "name": r.name, "created_ns": r.created_ns, "dataset_name": r.dataset_name,
            "dataset_version": r.dataset_version, "git_sha": r.git_sha, "metadata": r.meta,
            "summary": r.summary}


def list_runs(db: Session, limit: int = 100) -> list[dict[str, Any]]:
    return [run_dict(r) for r in db.scalars(select(RunRow).order_by(RunRow.created_ns.desc())
                                            .limit(limit)).all()]


def load_run(db: Session, run_id: str) -> EvalRun | None:
    r = db.get(RunRow, run_id)
    if r is None:
        return None
    res = db.scalars(select(RunResultRow).where(RunResultRow.run_id == run_id)).all()
    return EvalRun(id=r.id, name=r.name, created_at=r.created_ns / 1e9,
                   dataset={"name": r.dataset_name, "version": r.dataset_version},
                   metadata=r.meta or {},
                   results=[{"example_id": x.example_id, "repeat": x.repeat, "scores": x.scores,
                             "output": x.output, "error": x.error, "trace_id": x.trace_id,
                             "tags": x.tags} for x in res])


def get_run(db: Session, run_id: str) -> dict[str, Any] | None:
    r = db.get(RunRow, run_id)
    run = load_run(db, run_id)
    if r is None or run is None:
        return None
    by_tag = {}
    for m in run.metrics():
        acc: dict[str, list[float]] = {}
        for res in run.results:
            v = res["scores"].get(m)
            if v is None:
                continue
            for t in res.get("tags") or []:
                acc.setdefault(t, []).append(float(v))
        by_tag[m] = {t: float(np.mean(v)) for t, v in sorted(acc.items())}
    return {**run_dict(r), "results": run.results, "by_tag": by_tag}


def compare_runs(db: Session, baseline_id: str, candidate_id: str,
                 alpha: float = 0.05) -> dict[str, Any] | None:
    b, c = load_run(db, baseline_id), load_run(db, candidate_id)
    if b is None or c is None:
        return None
    metrics = sorted(set(b.metrics()) & set(c.metrics()) - {"error"})
    rules = [MetricRule(name=m, direction="lower" if m in LOWER_IS_BETTER else "higher")
             for m in metrics]
    return evaluate_gate(b, c, rules, alpha=alpha, n_boot=4000).to_dict()


# ----------------------------------------------------------------- gates ----
def save_gate(db: Session, report: dict[str, Any], markdown: str,
              title: str | None = None, ts_ns: int | None = None) -> int:
    row = GateRow(created_ns=ts_ns or time.time_ns(), status=report["status"],
                  baseline_run=report["baseline"].get("id"),
                  candidate_run=report["candidate"].get("id"),
                  title=title or report["candidate"].get("name"), report=report, markdown=markdown)
    db.add(row)
    db.commit()
    return row.id


def list_gates(db: Session, limit: int = 100) -> list[dict[str, Any]]:
    rows = db.scalars(select(GateRow).order_by(GateRow.created_ns.desc()).limit(limit)).all()
    return [{"id": g.id, "created_ns": g.created_ns, "status": g.status, "title": g.title,
             "baseline_run": g.baseline_run, "candidate_run": g.candidate_run,
             "verdicts": [{"metric": v["metric"], "status": v["status"], "delta": v["delta"]}
                          for v in g.report.get("verdicts", [])]} for g in rows]


def get_gate(db: Session, gate_id: int) -> dict[str, Any] | None:
    g = db.get(GateRow, gate_id)
    if g is None:
        return None
    return {"id": g.id, "created_ns": g.created_ns, "status": g.status, "title": g.title,
            "report": g.report, "markdown": g.markdown}


# ----------------------------------------------------------- experiments ----
def create_experiment(db: Session, key: str, name: str, variants: list[dict[str, Any]],
                      metric: str = "resolved", hypothesis: str | None = None,
                      mde: float | None = None, alpha: float = 0.05,
                      ts_ns: int | None = None) -> dict[str, Any]:
    if len(variants) != 2:
        raise ValueError("experiments compare exactly two variants (control first)")
    if db.get(ExperimentRow, key) is not None:
        raise ValueError(f"experiment {key!r} exists")
    db.add(ExperimentRow(key=key, name=name, hypothesis=hypothesis, variants=variants,
                         metric=metric, mde=mde, alpha=alpha, status="running",
                         created_ns=ts_ns or time.time_ns()))
    db.commit()
    return {"key": key}


def record_events(db: Session, key: str, events: list[dict[str, Any]]) -> int:
    exp = db.get(ExperimentRow, key)
    if exp is None:
        raise KeyError(key)
    names = {v["name"] for v in exp.variants}
    for e in events:
        if e["variant"] not in names:
            raise ValueError(f"unknown variant {e['variant']!r}")
        db.add(ExperimentEventRow(experiment_key=key, unit_id=str(e["unit_id"]),
                                  variant=e["variant"], outcome=e.get("outcome"),
                                  trace_id=e.get("trace_id"), ts_ns=e.get("ts_ns") or time.time_ns()))
    db.commit()
    return len(events)


def list_experiments(db: Session) -> list[dict[str, Any]]:
    out = []
    for e in db.scalars(select(ExperimentRow).order_by(ExperimentRow.created_ns.desc())).all():
        a = analyze_experiment(db, e.key, checkpoints=0)
        out.append({"key": e.key, "name": e.name, "status": e.status, "metric": e.metric,
                    "variants": e.variants, "created_ns": e.created_ns,
                    "n": sum(x["n"] for x in a["arms"]), "decision": a["sequential"]["decision"],
                    "delta": a["sequential"]["delta"], "srm_p": a["srm_p"]})
    return out


def analyze_experiment(db: Session, key: str, checkpoints: int = 40) -> dict[str, Any]:
    exp = db.get(ExperimentRow, key)
    if exp is None:
        raise KeyError(key)
    ev = db.execute(select(ExperimentEventRow.variant, ExperimentEventRow.outcome,
                           ExperimentEventRow.ts_ns).where(
        ExperimentEventRow.experiment_key == key, ExperimentEventRow.outcome.is_not(None))
        .order_by(ExperimentEventRow.ts_ns)).all()
    control, treat = exp.variants[0]["name"], exp.variants[1]["name"]
    weights = [float(v.get("weight", 1)) for v in exp.variants]
    var = np.array([e[0] for e in ev])
    y = np.array([e[1] for e in ev], dtype=float)
    ts = np.array([e[2] for e in ev], dtype=np.int64)
    ya, yb = y[var == control], y[var == treat]
    a, b = arm_stats(ya), arm_stats(yb)
    alpha = exp.alpha or 0.05
    sd0 = math.sqrt(a.var) if a.var > 0 else 0.5
    tau = default_tau(sd0, exp.mde)
    fixed = welch_test(a, b, alpha=alpha)
    # Walk the data in time order: the always-valid p-value is a running minimum.
    series = []
    p_run = 1.0
    if checkpoints and y.size >= 20:
        cuts = np.unique(np.linspace(20, y.size, checkpoints).astype(int))
        for c in cuts:
            va, vb = var[:c] == control, var[:c] == treat
            sa, sb = arm_stats(y[:c][va]), arm_stats(y[:c][vb])
            seq = msprt(sa, sb, tau=tau, alpha=alpha, prev_p=p_run)
            p_run = seq.p_value
            naive = welch_test(sa, sb, alpha=alpha)
            series.append({"n": int(c), "t_ns": int(ts[c - 1]), "delta": seq.delta,
                           "always_valid_p": seq.p_value, "cs_low": _fin(seq.ci_low),
                           "cs_high": _fin(seq.ci_high), "naive_p": naive.p_value,
                           "naive_low": _fin(naive.ci_low), "naive_high": _fin(naive.ci_high)})
    final = msprt(a, b, tau=tau, alpha=alpha, prev_p=p_run)
    decision = {"b_better": f"{treat} wins", "a_better": f"{control} wins"}.get(final.decision,
                                                                                "keep running")
    needed = None
    if exp.mde and 0 < a.mean < 1:
        needed = two_prop_sample_size(a.mean, exp.mde, alpha=alpha)
    return {
        "experiment": {"key": exp.key, "name": exp.name, "hypothesis": exp.hypothesis,
                       "variants": exp.variants, "metric": exp.metric, "mde": exp.mde,
                       "alpha": alpha, "status": exp.status, "created_ns": exp.created_ns},
        "arms": [{"variant": control, "n": a.n, "mean": a.mean, "sd": math.sqrt(a.var)},
                 {"variant": treat, "n": b.n, "mean": b.mean, "sd": math.sqrt(b.var)}],
        "srm_p": srm_pvalue([a.n, b.n], weights),
        "fixed_horizon": fixed.to_dict(),
        "sequential": {**final.to_dict(), "decision": decision, "tau": tau,
                       "ci_low": _fin(final.ci_low), "ci_high": _fin(final.ci_high)},
        "needed_per_arm": needed,
        "series": series,
    }


def _fin(x: float) -> float | None:
    return None if x is None or math.isinf(x) or math.isnan(x) else float(x)
