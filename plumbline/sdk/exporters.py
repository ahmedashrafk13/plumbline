"""Span exporters. The HTTP exporter batches on a background thread so tracing
never blocks the request path; if the server is down, spans spill to a local
JSONL file instead of being lost."""
from __future__ import annotations

import atexit
import json
import os
import queue
import threading
import time
from pathlib import Path
from typing import Any


class NoopExporter:
    def export(self, span: dict[str, Any]) -> None:
        pass

    def flush(self) -> None:
        pass


class MemoryExporter:
    """Keeps spans in a list: for tests and for in-process eval runs."""

    def __init__(self) -> None:
        self.spans: list[dict[str, Any]] = []
        self._lock = threading.Lock()

    def export(self, span: dict[str, Any]) -> None:
        with self._lock:
            self.spans.append(span)

    def flush(self) -> None:
        pass

    def traces(self) -> dict[str, list[dict[str, Any]]]:
        out: dict[str, list[dict[str, Any]]] = {}
        for s in self.spans:
            out.setdefault(s["trace_id"], []).append(s)
        return out


class JsonlExporter:
    def __init__(self, path: str | os.PathLike) -> None:
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self._lock = threading.Lock()

    def export(self, span: dict[str, Any]) -> None:
        line = json.dumps(span, default=str)
        with self._lock, self.path.open("a", encoding="utf-8") as f:
            f.write(line + "\n")

    def flush(self) -> None:
        pass


class HttpExporter:
    """Batches spans and POSTs them to ``{endpoint}/v1/spans``."""

    def __init__(self, endpoint: str, api_key: str | None = None, batch_size: int = 100,
                 flush_interval: float = 1.0, max_queue: int = 10_000,
                 spill_path: str | os.PathLike = ".plumbline/spill.jsonl",
                 timeout: float = 5.0) -> None:
        import httpx

        self.url = endpoint.rstrip("/") + "/v1/spans"
        headers = {"content-type": "application/json"}
        key = api_key or os.environ.get("PLUMBLINE_API_KEY")
        if key:
            headers["authorization"] = f"Bearer {key}"
        self._client = httpx.Client(timeout=timeout, headers=headers)
        self._q: queue.Queue[dict[str, Any]] = queue.Queue(maxsize=max_queue)
        self.batch_size = batch_size
        self.flush_interval = flush_interval
        self.spill = JsonlExporter(spill_path)
        self.dropped = 0
        self.sent = 0
        self._stop = threading.Event()
        self._idle = threading.Event()
        self._idle.set()
        self._thread = threading.Thread(target=self._run, name="plumbline-exporter",
                                        daemon=True)
        self._thread.start()
        atexit.register(self.shutdown)

    def export(self, span: dict[str, Any]) -> None:
        try:
            self._idle.clear()
            self._q.put_nowait(span)
        except queue.Full:
            self.dropped += 1  # never block the caller's request path

    def _drain(self, limit: int) -> list[dict[str, Any]]:
        batch: list[dict[str, Any]] = []
        while len(batch) < limit:
            try:
                batch.append(self._q.get_nowait())
            except queue.Empty:
                break
        return batch

    def _send(self, batch: list[dict[str, Any]]) -> None:
        payload = json.dumps({"spans": batch}, default=str)
        for attempt in range(3):
            try:
                r = self._client.post(self.url, content=payload)
                if r.status_code < 300:
                    self.sent += len(batch)
                    return
                if 400 <= r.status_code < 500 and r.status_code != 429:
                    break  # client error: retrying will not help
            except Exception:
                pass
            time.sleep(0.2 * (2 ** attempt))
        for s in batch:
            self.spill.export(s)

    def _run(self) -> None:
        last = time.monotonic()
        while not self._stop.is_set():
            if self._q.qsize() >= self.batch_size or (
                    time.monotonic() - last >= self.flush_interval and not self._q.empty()):
                batch = self._drain(self.batch_size)
                if batch:
                    self._send(batch)
                last = time.monotonic()
            elif self._q.empty():
                self._idle.set()
                time.sleep(0.05)
            else:
                time.sleep(0.01)

    def flush(self, timeout: float = 10.0) -> None:
        deadline = time.monotonic() + timeout
        while not self._q.empty() and time.monotonic() < deadline:
            batch = self._drain(self.batch_size)
            if batch:
                self._send(batch)
        self._idle.wait(timeout=max(0.0, deadline - time.monotonic()))

    def shutdown(self) -> None:
        if self._stop.is_set():
            return
        self.flush()
        self._stop.set()
        self._thread.join(timeout=2)
        self._client.close()
