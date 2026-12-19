"""LTM executor — parallel fan-out with a time budget.

Replaces the serial ``for backend in chosen: for m in modes: backend.search(...)``
loop: every (backend, mode) pair is one job on a small thread pool. A job that
breaks the budget or raises never breaks the answer — partial results and an
honest error list come back.
"""

from __future__ import annotations

import concurrent.futures as cf
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable


@dataclass
class FanOut:
    results: list[tuple[str, list[dict[str, Any]]]] = field(default_factory=list)  # (job name, hits)
    errors: list[tuple[str, str]] = field(default_factory=list)                     # (job name, "Type: msg")
    timed_out: list[str] = field(default_factory=list)
    elapsed_ms: int = 0


def fan_out(jobs: Iterable[tuple[str, Callable[[], Any]]], *,
            budget_s: float = 2.0, max_workers: int = 8) -> FanOut:
    """Run ``jobs`` (name, callable) concurrently within ``budget_s`` seconds.

    Results keep submission order (deterministic independent of worker finish
    order); errors are isolated per job; jobs still running at the deadline are
    cancelled and reported in ``timed_out`` — their partial read is discarded.
    """
    started = time.time()
    job_list = list(jobs)
    out = FanOut()
    if not job_list:
        return out
    workers = max(1, min(max_workers, len(job_list)))
    pool = cf.ThreadPoolExecutor(max_workers=workers, thread_name_prefix="memrack-ltm")
    try:
        futures = [(name, pool.submit(fn)) for name, fn in job_list]
        deadline = started + max(0.001, float(budget_s))
        collected: dict[int, list[dict[str, Any]]] = {}
        for idx, (name, fut) in enumerate(futures):
            remaining = deadline - time.time()
            try:
                collected[idx] = fut.result(timeout=remaining if remaining > 0 else 0) or []
            except cf.TimeoutError:
                fut.cancel()
                out.timed_out.append(name)
            except Exception as exc:  # noqa: BLE001 — isolation is the contract
                out.errors.append((name, "%s: %s" % (type(exc).__name__, exc)))
        for idx, (name, _fut) in enumerate(futures):
            if idx in collected:
                out.results.append((name, collected[idx]))
        out.elapsed_ms = int((time.time() - started) * 1000)
    finally:
        pool.shutdown(wait=False, cancel_futures=True)
    return out
