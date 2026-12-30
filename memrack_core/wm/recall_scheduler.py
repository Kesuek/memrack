"""recall_scheduler.py — global per-backend recall scheduler (W2 WM).

One scheduler per client/process (sessions share it; pinboards stay per session):

    scheduler.request(session_id, epoch_expected, query, candidates, on_result,
                      limit=..., epoch_ok=...)

`candidates` are `(backend, mode)` pairs; `request` answers one action per
candidate: `started`, `pending`, `deduped`, `dropped` or `closed`.

Laws baked in here:
- Per backend ONE in-flight search (single-flight), a bounded pending queue
  (`queue` entries, newest wins on overflow; `queue: 0` means no pending at all,
  a new request is dropped) and a cooldown after every finished search
  (`cooldown_s`, measured from completion). One lazily started daemon thread
  per backend waits on a Condition — no busy loops, threads = number of
  backends used. A request that finds the backend free, no pending job and the
  cooldown elapsed starts immediately.
- The job callable is injected (`run_job(backend, mode, query, limit,
  session_id) -> list[hits]`), the clock is injected (`now() -> float`,
  default `time.monotonic`, `wake()` re-checks deadlines after a clock jump).
  This module never imports LTM, backends, flows or a store: WM imports only
  `memrack_core.kernel` + stdlib.
- Results are delivered one by one through `on_result(hits, backend, mode,
  query)`. The caller's epoch guard (`epoch_ok(epoch_expected) -> bool`) is
  consulted right before delivery: a false or failing guard drops the result
  and counts it (`wm.recall.stale`). The scheduler invents no session semantics
  of its own — the caller closes over its session/epoch state.
- An empty result or a failing job publishes nothing; the cooldown still runs
  and the failure stays isolated (`wm.recall.errors`). A raising callback is
  isolated the same way and never kills the worker.
- An identical `(backend, query)` already in flight or pending is skipped
  (dedupe: no second backend call, no second callback). The dedupe key carries
  no session, so a second session asking the exact same query on the same
  backend is skipped too; once the job finished the query may run again.
- `close(timeout)` stops the worker threads, discards pending jobs and is
  idempotent; an in-flight job that finishes after close is not delivered.
- Config: `wm.recall_backends` (`kernel.config.WmConfig`) maps backend name to
  `{"queue": int 0..32, "cooldown_s": float 0..3600}`; backends not listed use
  the `default` entry. `stats()` exposes queues, cooldowns and counters.
- Telemetry goes to `memrack_core.kernel.telemetry` under `wm.recall.*`:
  runs (every executed job), hits (hits produced), errors (failing job or
  callback), stale (guard dropped a produced result).
"""

from __future__ import annotations

import threading
import time
from collections import deque
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from memrack_core.kernel import telemetry
from memrack_core.kernel.config import DEFAULT_RECALL_BACKENDS, WmConfig

__all__ = ["RecallScheduler"]

# telemetry names (kernel.telemetry NAME_RE: wm.<segment>...)
M_RECALL_RUNS = "wm.recall.runs"
M_RECALL_HITS = "wm.recall.hits"
M_RECALL_ERRORS = "wm.recall.errors"
M_RECALL_STALE = "wm.recall.stale"

_DEFAULT_BACKEND = "default"


def _ping(counter: Callable[..., Any], name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort a scheduler step."""
    try:
        counter(name, n)
    except Exception:
        pass


def _config_table(config: Any) -> Mapping[str, Any]:
    """Read the `wm.recall_backends` table out of a Config/WmConfig/section mapping."""
    if config is None:
        return {}
    if isinstance(config, Mapping):
        if "recall_backends" in config:
            table = config["recall_backends"]
        else:
            nested = config.get("wm")
            table = nested.get("recall_backends") if isinstance(nested, Mapping) else None
        return table if isinstance(table, Mapping) else {}
    section = getattr(config, "wm", config)
    table = getattr(section, "recall_backends", None)
    return table if isinstance(table, Mapping) else {}


def _normalize_table(raw: Any) -> dict[str, dict[str, Any]]:
    """Start from the default table and overlay (defensively coerced) entries."""
    table = {name: dict(entry) for name, entry in DEFAULT_RECALL_BACKENDS.items()}
    if not isinstance(raw, Mapping):
        return table
    for key, entry in raw.items():
        if not isinstance(key, str) or not key.strip():
            continue
        name = key.strip()
        base = table.get(name, table[_DEFAULT_BACKEND])
        if not isinstance(entry, Mapping):
            continue
        queue = entry.get("queue", base["queue"])
        cooldown = entry.get("cooldown_s", base["cooldown_s"])
        if isinstance(queue, bool) or not isinstance(queue, (int, float)):
            queue = base["queue"]
        if isinstance(cooldown, bool) or not isinstance(cooldown, (int, float)):
            cooldown = base["cooldown_s"]
        table[name] = {
            "queue": max(0, min(32, int(queue))),
            "cooldown_s": max(0.0, min(3600.0, float(cooldown))),
        }
    return table


def _recall_limit(config: Any) -> int:
    if config is None:
        return WmConfig.recall_limit
    if isinstance(config, Mapping):
        section = config.get("wm") if isinstance(config.get("wm"), Mapping) else config
        value = section.get("recall_limit", WmConfig.recall_limit)
    else:
        section = getattr(config, "wm", config)
        value = getattr(section, "recall_limit", WmConfig.recall_limit)
    if isinstance(value, bool) or not isinstance(value, int) or value <= 0:
        return WmConfig.recall_limit
    return value


class _Job:
    """One requested (backend, mode) search."""

    __slots__ = ("backend", "mode", "query", "limit", "session_id",
                 "epoch", "on_result", "epoch_ok")

    def __init__(
        self,
        backend: str,
        mode: str,
        query: str,
        limit: int,
        session_id: Any,
        epoch: Any,
        on_result: Callable[..., Any] | None,
        epoch_ok: Callable[[Any], bool] | None,
    ) -> None:
        self.backend = backend
        self.mode = mode
        self.query = query
        self.limit = limit
        self.session_id = session_id
        self.epoch = epoch
        self.on_result = on_result
        self.epoch_ok = epoch_ok


class _BackendState:
    """Per-backend queue/cooldown state; every field is guarded by the scheduler lock."""

    __slots__ = (
        "name", "cond", "in_flight", "pending", "queue_limit", "cooldown_s",
        "cooldown_until", "thread", "runs", "hits", "errors", "stale", "evicted",
        "last_error",
    )

    def __init__(
        self, name: str, lock: Any, queue_limit: int, cooldown_s: float
    ) -> None:
        self.name = name
        self.cond = threading.Condition(lock)
        self.in_flight: _Job | None = None
        self.pending: deque[_Job] = deque()
        self.queue_limit = queue_limit
        self.cooldown_s = cooldown_s
        self.cooldown_until = float("-inf")
        self.thread: threading.Thread | None = None
        self.runs = 0
        self.hits = 0
        self.errors = 0
        self.stale = 0
        self.evicted = 0
        self.last_error: str | None = None


class RecallScheduler:
    """Global recall scheduler: single-flight + bounded queue + cooldown per backend."""

    def __init__(
        self,
        config: Any = None,
        *,
        run_job: Callable[[str, str, str, int, str], Iterable[Any]],
        now: Callable[[], float] | None = None,
        backends: Mapping[str, Mapping[str, Any]] | None = None,
    ) -> None:
        if not callable(run_job):
            raise TypeError("run_job must be callable")
        self._lock = threading.RLock()
        self._idle_cond = threading.Condition(self._lock)
        self._now = now if callable(now) else time.monotonic
        self._run_job = run_job
        self._limit = _recall_limit(config)
        self._table = _normalize_table(
            backends if backends is not None else _config_table(config)
        )
        self._states: dict[str, _BackendState] = {}
        self._threads: dict[str, threading.Thread] = {}
        self._closed = False

    # ── public surface ──

    def request(
        self,
        session_id: Any,
        epoch_expected: Any,
        query: Any,
        candidates: Iterable[tuple[str, str]],
        on_result: Callable[[list[Any], str, str, str], Any] | None = None,
        *,
        limit: int | None = None,
        epoch_ok: Callable[[Any], bool] | None = None,
    ) -> dict[tuple[str, str], str]:
        """Submit recall candidates; returns the action taken per `(backend, mode)`.

        `limit` defaults to `wm.recall_limit`. `epoch_ok(epoch_expected)` is the
        optional caller-side epoch guard consulted when a job produced hits.
        """
        query_text = "" if query is None else str(query)
        pairs = [(str(backend), str(mode)) for backend, mode in (candidates or ())]
        actions: dict[tuple[str, str], str] = {}
        if not query_text.strip() or not pairs:
            return actions
        lim = self._limit if limit is None else int(limit)
        with self._lock:
            now = self._now()
            for backend, mode in pairs:
                if self._closed:
                    actions[(backend, mode)] = "closed"
                    continue
                state = self._state(backend)
                job = _Job(
                    backend, mode, query_text, lim, session_id, epoch_expected,
                    on_result, epoch_ok,
                )
                if self._is_duplicate(state, query_text):
                    actions[(backend, mode)] = "deduped"
                    continue
                if (
                    state.in_flight is None
                    and not state.pending
                    and now >= state.cooldown_until
                ):
                    state.in_flight = job
                    self._ensure_thread(state)
                    state.cond.notify_all()
                    actions[(backend, mode)] = "started"
                    continue
                if state.queue_limit <= 0:
                    # queue 0 = no pending: only an in-flight search is allowed
                    actions[(backend, mode)] = "dropped"
                    continue
                if len(state.pending) >= state.queue_limit:
                    state.pending.popleft()  # newest wins: the oldest pending job flies
                    state.evicted += 1
                state.pending.append(job)
                self._ensure_thread(state)
                state.cond.notify_all()
                actions[(backend, mode)] = "pending"
        return actions

    def wake(self) -> int:
        """Nudge worker threads to re-check their cooldown deadline (injected clocks)."""
        with self._lock:
            states = list(self._states.values())
            for state in states:
                state.cond.notify_all()
            return len(states)

    def stats(self) -> dict[str, Any]:
        """Structural snapshot for tests/telemetry: queues, cooldowns, counters, threads."""
        with self._lock:
            now = self._now()
            totals = {"runs": 0, "hits": 0, "errors": 0, "stale": 0}
            backends: dict[str, dict[str, Any]] = {}
            for name, state in sorted(self._states.items()):
                backends[name] = {
                    "in_flight": state.in_flight is not None,
                    "pending": len(state.pending),
                    "queue": state.queue_limit,
                    "cooldown_s": state.cooldown_s,
                    "cooldown_remaining_s": max(0.0, state.cooldown_until - now),
                    "runs": state.runs,
                    "hits": state.hits,
                    "errors": state.errors,
                    "stale": state.stale,
                    "evicted": state.evicted,
                    "thread_alive": bool(
                        state.thread is not None and state.thread.is_alive()
                    ),
                    "last_error": state.last_error,
                }
                for key in totals:
                    totals[key] += backends[name][key]
            return {
                "closed": self._closed,
                "threads": sorted(
                    thread.name
                    for thread in self._threads.values()
                    if thread.is_alive()
                ),
                "backends": backends,
                "totals": totals,
            }

    def wait_idle(self, timeout: float = 5.0) -> bool:
        """Block until no backend has an in-flight or pending job (timeout in seconds)."""
        deadline = time.monotonic() + max(0.0, float(timeout))
        with self._lock:
            while True:
                busy = any(
                    state.in_flight is not None or state.pending
                    for state in self._states.values()
                )
                if not busy:
                    return True
                remaining = deadline - time.monotonic()
                if remaining <= 0:
                    return False
                self._idle_cond.wait(timeout=remaining)

    def close(self, timeout: float = 5.0) -> dict[str, Any]:
        """Stop the scheduler: discard pending jobs, join threads, idempotent."""
        with self._lock:
            already = self._closed
            self._closed = True
            dropped = 0
            for state in self._states.values():
                dropped += len(state.pending)
                state.pending.clear()
                state.cond.notify_all()
            threads = [t for t in self._threads.values() if t.is_alive()]
            self._idle_cond.notify_all()
        deadline = time.monotonic() + max(0.0, float(timeout))
        for thread in threads:
            if thread is threading.current_thread():
                continue
            remaining = deadline - time.monotonic()
            if remaining <= 0:
                break
            thread.join(timeout=remaining)
        alive = [thread.name for thread in threads if thread.is_alive()]
        return {
            "already_closed": already,
            "dropped": dropped,
            "joined": len(threads) - len(alive),
            "alive": alive,
        }

    # ── internals (callers hold self._lock unless noted) ──

    def _is_duplicate(self, state: _BackendState, query: str) -> bool:
        """Dedupe: an identical (backend, query) is already in flight or pending."""
        if state.in_flight is not None and state.in_flight.query == query:
            return True
        return any(job.query == query for job in state.pending)

    def _state(self, backend: str) -> _BackendState:
        state = self._states.get(backend)
        if state is None:
            entry = self._table.get(backend, self._table[_DEFAULT_BACKEND])
            state = _BackendState(
                backend, self._lock, entry["queue"], entry["cooldown_s"]
            )
            self._states[backend] = state
        return state

    def _ensure_thread(self, state: _BackendState) -> None:
        if state.thread is not None:
            return
        thread = threading.Thread(
            target=self._worker,
            args=(state,),
            name=f"wm-recall-{state.name}",
            daemon=True,
        )
        state.thread = thread
        self._threads[state.name] = thread
        thread.start()

    def _worker(self, state: _BackendState) -> None:
        while True:
            with state.cond:
                while True:
                    if self._closed:
                        state.in_flight = None  # never-started job is dropped
                        self._idle_cond.notify_all()
                        return
                    if state.in_flight is not None:
                        job = state.in_flight
                        break
                    if not state.pending:
                        state.cond.wait()
                        continue
                    remaining = state.cooldown_until - self._now()
                    if remaining > 0:
                        state.cond.wait(timeout=remaining)
                        continue
                    job = state.pending.popleft()
                    state.in_flight = job
                    break
            self._execute(state, job)

    def _execute(self, state: _BackendState, job: _Job) -> None:
        error: Exception | None = None
        hits: list[Any] = []
        try:
            produced = self._run_job(
                job.backend, job.mode, job.query, job.limit, job.session_id
            )
            hits = list(produced) if produced is not None else []
        except Exception as exc:  # isolated: a failing backend never kills the worker
            error = exc
        finished = self._now()
        with self._lock:
            state.cooldown_until = finished + state.cooldown_s
            state.in_flight = None
            state.runs += 1
            closed = self._closed
            if error is not None:
                state.errors += 1
                state.last_error = f"{type(error).__name__}: {error}"
            elif hits:
                state.hits += len(hits)
        _ping(telemetry.counter, M_RECALL_RUNS)
        if error is not None:
            _ping(telemetry.counter, M_RECALL_ERRORS)
        elif hits and not closed:
            _ping(telemetry.counter, M_RECALL_HITS, len(hits))
            delivered = True
            if job.epoch_ok is not None:
                try:
                    delivered = bool(job.epoch_ok(job.epoch))
                except Exception:
                    delivered = False
            if delivered:
                self._deliver(state, job, hits)
            else:
                _ping(telemetry.counter, M_RECALL_STALE)
                with self._lock:
                    state.stale += 1
        with self._lock:
            self._idle_cond.notify_all()

    def _deliver(self, state: _BackendState, job: _Job, hits: list[Any]) -> None:
        if job.on_result is None:
            return
        try:
            job.on_result(hits, job.backend, job.mode, job.query)
        except Exception as exc:  # a broken callback never kills the worker
            _ping(telemetry.counter, M_RECALL_ERRORS)
            with self._lock:
                state.errors += 1
                state.last_error = f"{type(exc).__name__}: {exc}"
