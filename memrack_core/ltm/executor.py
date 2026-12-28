"""executor.py — parallel fan-out with one total time budget and isolated failures.

`fan_out(jobs, *, budget_s=2.0, max_workers=8)` runs zero-argument callables
on daemon worker threads and returns a `FanOut` with one result slot per job,
in job order. The budget is a TOTAL wall-clock budget for the whole call: the
call returns when all jobs finished or when the budget elapsed, whichever comes
first. Partial results of finished jobs are kept; unfinished jobs become
timeout errors; a raised exception is isolated to its own slot and never
stops its siblings. Result and error order always follow the input job order,
never the completion order.

`max_workers` bounds how many jobs execute at the same time (a semaphore gate).
Every worker is a daemon thread and the caller stops joining at the deadline,
so a job that hangs past the budget (e.g. a dead backend call) is abandoned
without blocking the caller OR interpreter shutdown. There is no cooperative
cancellation: an abandoned job simply runs out on its daemon thread.
"""

from __future__ import annotations

import threading
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

__all__ = ["FanOut", "fan_out"]

_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_WORKERS = 8


@dataclass
class FanOut:
    """Outcome of one `fan_out` call, aligned with the input job order.

    - `results`: one slot per job; the job's return value, or `None` when the
      job failed or ran out of the time budget.
    - `errors`: one entry per failed or timed-out job, ordered by job index:
      `{"index": int, "error": "<Type>: <message>", "timeout": bool}`.
    """

    results: list[Any] = field(default_factory=list)
    errors: list[dict[str, Any]] = field(default_factory=list)


def _validate_budget(budget_s: Any) -> float:
    if isinstance(budget_s, bool) or not isinstance(budget_s, (int, float)):
        raise ValueError(f"invalid budget_s {budget_s!r} (expected a positive number)")
    budget = float(budget_s)
    if not budget > 0:
        raise ValueError(f"invalid budget_s {budget_s!r} (expected a positive number)")
    return budget


def _validate_max_workers(max_workers: Any) -> int:
    if (
        isinstance(max_workers, bool)
        or not isinstance(max_workers, int)
        or max_workers < 1
    ):
        raise ValueError(
            f"invalid max_workers {max_workers!r} (expected a positive int)"
        )
    return max_workers


def fan_out(
    jobs: Iterable[Callable[[], Any]],
    *,
    budget_s: float = _DEFAULT_BUDGET_S,
    max_workers: int = _DEFAULT_MAX_WORKERS,
) -> FanOut:
    """Run `jobs` in parallel; deterministic result/error order, one total budget."""
    budget = _validate_budget(budget_s)
    workers_cap = _validate_max_workers(max_workers)
    funcs: list[Callable[[], Any]] = []
    for index, job in enumerate(jobs):
        if not callable(job):
            raise ValueError(f"invalid job at index {index}: not callable")
        funcs.append(job)

    fan = FanOut(results=[None] * len(funcs))
    if not funcs:
        return fan

    deadline = time.monotonic() + budget
    gate = threading.Semaphore(min(workers_cap, len(funcs)))
    lock = threading.Lock()
    outcomes: list[tuple[str, Any] | None] = [None] * len(funcs)

    def record(index: int, kind: str, payload: Any) -> None:
        with lock:
            outcomes[index] = (kind, payload)

    def run_job(index: int, func: Callable[[], Any]) -> None:
        remaining = deadline - time.monotonic()
        if remaining <= 0 or not gate.acquire(timeout=remaining):
            return  # never got a slot inside the budget -> timeout
        try:
            if deadline - time.monotonic() <= 0:
                return
            try:
                value = func()
            except BaseException as exc:  # isolated per job, never escapes
                record(index, "error", f"{type(exc).__name__}: {exc}")
                return
            record(index, "ok", value)
        finally:
            gate.release()

    threads: list[threading.Thread] = []
    for index, func in enumerate(funcs):
        thread = threading.Thread(
            target=run_job,
            args=(index, func),
            name=f"memrack-fanout-{index}",
            daemon=True,
        )
        threads.append(thread)
        thread.start()

    for thread in threads:
        remaining = deadline - time.monotonic()
        if remaining <= 0:
            break
        thread.join(timeout=remaining)

    with lock:
        collected = list(outcomes)

    for index, outcome in enumerate(collected):
        if outcome is None:
            fan.errors.append(
                {
                    "index": index,
                    "error": f"TimeoutError: job exceeded {budget:g}s budget",
                    "timeout": True,
                }
            )
        elif outcome[0] == "error":
            fan.errors.append(
                {
                    "index": index,
                    "error": outcome[1],
                    "timeout": False,
                }
            )
        else:
            fan.results[index] = outcome[1]
    return fan
