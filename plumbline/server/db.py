"""Storage. SQLite by default (WAL mode); any SQLAlchemy URL works, e.g.
``postgresql+psycopg://user:pw@host/plumbline``."""
from __future__ import annotations

import os

from sqlalchemy import (JSON, BigInteger, Boolean, Column, Float, ForeignKey, Index, Integer,
                        String, Text, create_engine, event)
from sqlalchemy.orm import DeclarativeBase, sessionmaker


class Base(DeclarativeBase):
    pass


class SpanRow(Base):
    __tablename__ = "spans"
    id = Column(Integer, primary_key=True, autoincrement=True)
    span_id = Column(String(32), unique=True, nullable=False)
    trace_id = Column(String(64), index=True, nullable=False)
    parent_id = Column(String(32), nullable=True)
    project = Column(String(128), index=True, default="default")
    name = Column(String(256))
    kind = Column(String(32))
    start_ns = Column(BigInteger, index=True)
    end_ns = Column(BigInteger)
    status = Column(String(16), default="ok")
    error = Column(Text, nullable=True)
    model = Column(String(128), nullable=True)
    prompt_tokens = Column(Integer, nullable=True)
    completion_tokens = Column(Integer, nullable=True)
    cost_usd = Column(Float, nullable=True)
    input = Column(JSON, nullable=True)
    output = Column(JSON, nullable=True)
    attributes = Column(JSON, default=dict)


class TraceRow(Base):
    """One row per trace, maintained at ingest so listings and dashboards never
    have to aggregate the spans table."""
    __tablename__ = "traces"
    trace_id = Column(String(64), primary_key=True)
    project = Column(String(128), index=True, default="default")
    name = Column(String(256), nullable=True)
    start_ns = Column(BigInteger, index=True, nullable=True)
    duration_ms = Column(Float, nullable=True)
    status = Column(String(16), default="ok")
    span_count = Column(Integer, default=0)
    llm_calls = Column(Integer, default=0)
    total_tokens = Column(Integer, default=0)
    cost_usd = Column(Float, default=0.0)
    llm_latency_ms = Column(Float, default=0.0)
    prompt_version = Column(String(64), nullable=True, index=True)
    release = Column(String(64), nullable=True)
    user_id = Column(String(128), nullable=True)
    input_preview = Column(Text, nullable=True)
    output_preview = Column(Text, nullable=True)
    feedback = Column(Float, nullable=True)
    is_eval = Column(Boolean, default=False, index=True)


Index("ix_traces_project_start", TraceRow.project, TraceRow.start_ns)


class FeedbackRow(Base):
    __tablename__ = "feedback"
    id = Column(Integer, primary_key=True, autoincrement=True)
    trace_id = Column(String(64), index=True)
    score = Column(Float)
    kind = Column(String(32), default="thumbs")
    comment = Column(Text, nullable=True)
    created_ns = Column(BigInteger)


class DatasetRow(Base):
    __tablename__ = "datasets"
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String(128), index=True)
    version = Column(String(32))
    created_ns = Column(BigInteger)
    n = Column(Integer)
    tag_counts = Column(JSON, default=dict)
    description = Column(Text, nullable=True)


class DatasetItemRow(Base):
    __tablename__ = "dataset_items"
    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset_id = Column(Integer, ForeignKey("datasets.id", ondelete="CASCADE"), index=True)
    example_id = Column(String(128))
    data = Column(JSON)


class RunRow(Base):
    __tablename__ = "runs"
    id = Column(String(32), primary_key=True)
    name = Column(String(256))
    created_ns = Column(BigInteger, index=True)
    dataset_name = Column(String(128))
    dataset_version = Column(String(32))
    git_sha = Column(String(64), nullable=True)
    meta = Column(JSON, default=dict)
    summary = Column(JSON, default=dict)


class RunResultRow(Base):
    __tablename__ = "run_results"
    id = Column(Integer, primary_key=True, autoincrement=True)
    run_id = Column(String(32), ForeignKey("runs.id", ondelete="CASCADE"), index=True)
    example_id = Column(String(128))
    repeat = Column(Integer, default=0)
    scores = Column(JSON)
    output = Column(JSON, nullable=True)
    error = Column(Text, nullable=True)
    trace_id = Column(String(64), nullable=True)
    tags = Column(JSON, default=list)


class GateRow(Base):
    __tablename__ = "gates"
    id = Column(Integer, primary_key=True, autoincrement=True)
    created_ns = Column(BigInteger, index=True)
    status = Column(String(16))
    baseline_run = Column(String(32), nullable=True)
    candidate_run = Column(String(32), nullable=True)
    title = Column(String(256), nullable=True)
    report = Column(JSON)
    markdown = Column(Text)


class ExperimentRow(Base):
    __tablename__ = "experiments"
    key = Column(String(128), primary_key=True)
    name = Column(String(256))
    hypothesis = Column(Text, nullable=True)
    variants = Column(JSON)  # [{"name": "control", "prompt_version": "v2", "weight": 1}, ...]
    metric = Column(String(64), default="resolved")
    mde = Column(Float, nullable=True)
    alpha = Column(Float, default=0.05)
    status = Column(String(16), default="running")
    created_ns = Column(BigInteger)


class ExperimentEventRow(Base):
    __tablename__ = "experiment_events"
    id = Column(Integer, primary_key=True, autoincrement=True)
    experiment_key = Column(String(128), ForeignKey("experiments.key", ondelete="CASCADE"),
                            index=True)
    unit_id = Column(String(128))
    variant = Column(String(64))
    outcome = Column(Float, nullable=True)
    trace_id = Column(String(64), nullable=True)
    ts_ns = Column(BigInteger, index=True)


def make_engine(url: str | None = None):
    url = url or os.environ.get("PLUMBLINE_DB", "sqlite:///plumbline.db")
    kwargs = {}
    if url.startswith("sqlite"):
        kwargs["connect_args"] = {"check_same_thread": False, "timeout": 30}
    engine = create_engine(url, future=True, **kwargs)
    if url.startswith("sqlite"):
        @event.listens_for(engine, "connect")
        def _pragmas(conn, _):
            cur = conn.cursor()
            cur.execute("PRAGMA journal_mode=WAL")
            cur.execute("PRAGMA synchronous=NORMAL")
            cur.execute("PRAGMA foreign_keys=ON")
            cur.close()
    Base.metadata.create_all(engine)
    return engine


def make_session_factory(engine):
    return sessionmaker(bind=engine, expire_on_commit=False, future=True)
