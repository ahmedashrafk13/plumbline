"""Export a database to the JSON snapshot the static dashboard reads.

python -m plumbline.export_static --db sqlite:///demo.db --out web/dist/data

Every file is produced by the same service functions the live API uses, so the
hosted demo shows exactly what a running server would.
"""
from __future__ import annotations

import argparse
import itertools
import json
import shutil
from pathlib import Path

from sqlalchemy import select

from .server import service
from .server.db import ExperimentRow, GateRow, RunRow, TraceRow, make_engine, make_session_factory


def export(db_url: str, out: Path, calibration: Path | None = None) -> dict[str, int]:
    engine = make_engine(db_url)
    db = make_session_factory(engine)()
    if out.exists():
        shutil.rmtree(out)
    out.mkdir(parents=True)
    counts = {"files": 0}

    def write(name: str, obj) -> None:
        p = out / f"{name}.json"
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(obj, separators=(",", ":"), default=str), encoding="utf-8")
        counts["files"] += 1

    # "now" = end of the recorded data, so the snapshot does not age
    last = max(t for (t,) in db.execute(select(TraceRow.start_ns)) if t)
    for hours in (24, 168, 336):
        write(f"overview-{hours}", service.overview(db, hours=hours, now_ns=last + 1))
    traces = service.list_traces(db, limit=10**6)
    traces["items"] = traces["items"][:5000]
    write("traces", {"total": len(traces["items"]), "items": traces["items"]})
    trace_ids = [t["trace_id"] for t in traces["items"]]
    runs = service.list_runs(db)
    write("runs", runs)
    for r in runs:
        run = service.get_run(db, r["id"])
        write(f"run/{r['id']}", run)
        trace_ids += [x["trace_id"] for x in run["results"] if x.get("trace_id")]
    for a, b in itertools.permutations([r["id"] for r in runs], 2):
        write(f"compare/{a}__{b}", service.compare_runs(db, a, b))
    for tid in dict.fromkeys(trace_ids):
        t = service.get_trace(db, tid)
        if t:
            write(f"trace/{tid}", t)
    write("gates", service.list_gates(db))
    for (gid,) in db.execute(select(GateRow.id)):
        write(f"gate/{gid}", service.get_gate(db, gid))
    write("experiments", service.list_experiments(db))
    for (key,) in db.execute(select(ExperimentRow.key)):
        write(f"experiment/{key}", service.analyze_experiment(db, key))
    write("datasets", service.list_datasets(db))
    for d in service.list_datasets(db):
        write(f"dataset/{d['name']}", service.get_dataset(db, d["name"]))
    calibration = calibration or Path(__file__).resolve().parents[1] / "research" / "results" / "calibration.json"
    if calibration.exists():
        write("methods", json.loads(calibration.read_text(encoding="utf-8")))
    db.close()
    engine.dispose()
    return counts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", default="sqlite:///plumbline.db")
    ap.add_argument("--out", default="web/dist/data")
    args = ap.parse_args()
    print(export(args.db, Path(args.out)))


if __name__ == "__main__":
    main()
