"""executor.py — parallel fan-out with one total time budget and isolated failures.

`fan_out(jobs, *, budget_s=2.0, max_workers=8)` runs zero-argument callables
in a thread pool and returns a `FanOut` with one result slot per job, in job
order. The budget is a TOTAL wall-clock budget for the whole call: the call
returns when all jobs finished or when the budget elapsed, whichever comes
first. Partial results of finished jobs are kept; unfinished jobs become
timeout errors; a raised exception is isolated to its own slot and never
stops its siblings. Result and error order always follow the input job order,
never the completion order. An unfinished worker thread is abandoned (the
pool shuts down without waiting) so the caller never blocks past the budget.
"""

from __future__ import annotations

import time
from concurrent.futures import ThreadPoolExecutor, wait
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

    pool = ThreadPoolExecutor(
        max_workers=min(workers_cap, len(funcs)),
        thread_name_prefix="memrack-fanout",
    )
    try:
        futures = [pool.submit(func) for func in funcs]
        deadline = time.monotonic() + budget
        done, _not_done = wait(futures, timeout=max(0.0, deadline - time.monotonic()))
    finally:
        # Never block past the budget on an unfinished worker.
        pool.shutdown(wait=False, cancel_futures=True)

    for index, future in enumerate(futures):
        if future in done:
            try:
                fan.results[index] = future.result()
            except Exception as exc:  # isolated per job
                fan.errors.append(
                    {
                        "index": index,
                        "error": f"{type(exc).__name__}: {exc}",
                        "timeout": False,
                    }
                )
        else:
            fan.errors.append(
                {
                    "index": index,
                    "error": f"TimeoutError: job exceeded {budget:g}s budget",
                    "timeout": True,
                }
            )
    return fan
