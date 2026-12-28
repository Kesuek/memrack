"""jobs.py — the daemon's ingest worker lifecycle (the daemon is the store owner).

`JobService` wraps one ingest-capable backend with the shared `ltm.ingest`
queue engine (the same `ingest_jobs` table, claim gate, checkpoints and worker
loop as the embedded path) and owns a persistent daemon thread:

- `start()` — startup recovery (requeues abandoned `running` rows because no
  other worker survived, sweeps old terminal rows) and spawns the worker thread.
- `enqueue(source_ref, text=|path=...)` — writes one `queued` row, answers the
  queue wire (`job_id`, `status`) at once and wakes the worker.
- `job(job_id)` — the queue row view (or None when unknown).
- `stop()` — stops the worker thread and joins it; queued/running rows survive
  in the store for the next start (crash resume at the committed batch).

A rack without an ingest-capable backend (no `add_source` plus the public
coupling surface) gets an honest `ingest_unavailable` error from `enqueue`
instead of pretending a job was taken.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.kernel.log import get_logger
from memrack_core.ltm.ingest import DEFAULT_RETENTION_S, IngestQueue

__all__ = [
    "INGEST_COUPLING",
    "JobService",
    "build_job_service",
    "ingest_capable",
    "select_ingest_backend",
]

_LOG = get_logger("daemon.jobs")

INGEST_COUPLING: tuple[str, ...] = (
    "queue_store",
    "store_lock",
    "ingest_ready",
    "embed_batch_size",
    "embed_batch",
    "prepare_chunks",
    "read_source",
    "write_source_batch",
    "finalize_source",
)

UNAVAILABLE_REASON = "no ingest-capable backend in the rack (needs add_source + the ingest coupling surface)"


def ingest_capable(backend: Any) -> bool:
    """True when the backend carries `add_source` and the full ingest coupling surface."""
    if backend is None:
        return False
    if not callable(getattr(backend, "add_source", None)):
        return False
    return all(callable(getattr(backend, name, None)) for name in INGEST_COUPLING)


def select_ingest_backend(backends: Any) -> tuple[str, Any] | None:
    """First ingest-capable rack member in sorted name order, else None."""
    if backends is None:
        return None
    if isinstance(backends, Mapping):
        items = [(str(name), backends[name]) for name in sorted(backends)]
    elif isinstance(backends, Iterable) and not isinstance(backends, (str, bytes)):
        items = [
            (str(getattr(backend, "name", "") or ""), backend)
            for backend in backends
        ]
        items.sort(key=lambda pair: pair[0])
    else:
        return None
    for name, backend in items:
        if ingest_capable(backend):
            return name, backend
    return None


class JobService:
    """Ingest queue worker lifecycle bound to one ingest-capable backend."""

    def __init__(
        self,
        backend: Any = None,
        *,
        backend_name: str | None = None,
        retry_delay: float = 2.0,
        idle_poll_s: float = 0.05,
        max_age_s: float = DEFAULT_RETENTION_S,
        cleanup_on_start: bool = True,
    ) -> None:
        self._lock = threading.RLock()
        self._backend = backend if ingest_capable(backend) else None
        resolved_name = backend_name
        if resolved_name is None and self._backend is not None:
            raw_name = getattr(self._backend, "name", None)
            resolved_name = str(raw_name) if isinstance(raw_name, str) and raw_name else None
        self._backend_name = resolved_name if self._backend is not None else None
        self._idle_poll_s = max(0.001, float(idle_poll_s))
        self._max_age_s = float(max_age_s)
        self._cleanup_on_start = bool(cleanup_on_start)
        self._queue: IngestQueue | None = None
        if self._backend is not None:
            self._queue = IngestQueue(
                self._backend,
                retry_delay=max(0.0, float(retry_delay)),
                auto_start=False,
            )
        self._stop = threading.Event()
        self._wake = threading.Event()
        self._thread: threading.Thread | None = None
        self._processed = 0

    # ── state ──

    @property
    def available(self) -> bool:
        return self._queue is not None

    @property
    def backend_name(self) -> str | None:
        return self._backend_name

    @property
    def running(self) -> bool:
        thread = self._thread
        return thread is not None and thread.is_alive()

    @property
    def processed(self) -> int:
        return self._processed

    def summary(self) -> dict[str, Any]:
        return {
            "available": self.available,
            "running": self.running,
            "backend": self._backend_name,
            "counts": self.counts(),
        }

    def counts(self) -> dict[str, int]:
        if self._queue is None:
            return {}
        return self._queue.counts()

    # ── queue operations ──

    def enqueue(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int = 1200,
        chunk_overlap: int = 0,
        chunks_est: int | None = None,
    ) -> dict[str, Any]:
        """Queue one source and answer at once (or honest `ingest_unavailable`)."""
        if self._queue is None:
            return {"error": UNAVAILABLE_REASON, "error_kind": "ingest_unavailable"}
        result = self._queue.enqueue(
            source_ref,
            text=text,
            path=path,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            chunks_est=chunks_est,
        )
        self._wake.set()
        return result

    def job(self, job_id: int) -> dict[str, Any] | None:
        """Queue view of one job; ValueError for an invalid id, None when unknown."""
        if self._queue is None:
            if isinstance(job_id, bool) or not isinstance(job_id, int):
                raise ValueError(f"invalid job_id {job_id!r} (expected int)")
            return None
        return self._queue.status(job_id=job_id)

    # ── lifecycle ──

    def start(self) -> "JobService":
        """Recover abandoned rows, sweep old terminal rows, spawn the worker."""
        with self._lock:
            if self._queue is None:
                return self
            if self.running:
                return self
            self._stop.clear()
            self._wake.clear()
            try:
                requeued = self._queue.requeue_stuck_running(worker_live=False)
                if requeued:
                    _LOG.info(
                        "daemon ingest: %d abandoned running job(s) requeued", requeued
                    )
                if self._cleanup_on_start:
                    self._queue.cleanup(max_age_s=self._max_age_s)
            except Exception as exc:  # recovery must never block the daemon start
                _LOG.warning(
                    "daemon ingest startup recovery failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
            self._thread = threading.Thread(
                target=self._loop, name="memrack-daemon-ingest", daemon=True
            )
            self._thread.start()
        return self

    def stop(self, *, timeout: float = 5.0) -> None:
        """Stop the worker thread and join it; queued/running rows survive."""
        with self._lock:
            self._stop.set()
            self._wake.set()
            thread = self._thread
            if thread is None:
                return
            if thread.is_alive() and thread is not threading.current_thread():
                thread.join(timeout=timeout)
            if thread.is_alive():
                _LOG.warning("daemon ingest worker did not stop within %.1fs", timeout)
            else:
                self._thread = None

    def _loop(self) -> None:
        queue = self._queue
        assert queue is not None
        while not self._stop.is_set():
            try:
                outcome = queue.run_worker(stop=self._stop)
            except Exception as exc:  # one cycle must never kill the daemon worker
                _LOG.warning(
                    "daemon ingest cycle failed: %s: %s", type(exc).__name__, exc
                )
                outcome = {"processed": 0}
            processed = int(outcome.get("processed", 0) or 0)
            self._processed += processed
            if self._stop.is_set():
                break
            if processed == 0:
                self._wake.wait(timeout=self._idle_poll_s)
                self._wake.clear()


def build_job_service(backends: Any, **kwargs: Any) -> JobService:
    """JobService over the first ingest-capable rack member (or unavailable)."""
    selected = select_ingest_backend(backends)
    if selected is None:
        return JobService(None, **kwargs)
    name, backend = selected
    return JobService(backend, backend_name=name, **kwargs)
