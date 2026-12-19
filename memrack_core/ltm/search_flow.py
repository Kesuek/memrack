"""LTM explicit search flow — capability routing from the cards, parallel search,
RRF fusion, heat touch.

Differences to the v0.12.0 provider code (the two verified findings):
  * no hardcoded _SEARCH_MODES tuple: ``mode='all'`` is the union of the modes
    the chosen backends' cards carry; a mode no backend carries is an honest
    error (degradation law).
  * backend/mode fan-out runs on the executor (parallel, time budget, partial
    results, error isolation) instead of a serial loop.

Backends stay duck-typed like the existing ones: ``search(query, mode, limit)``,
optional ``touch(ids)``; modes come from ``cards[name]["modes"]``.
"""

from __future__ import annotations

import time
from typing import Any

from ..contracts import SearchRequest, union_modes
from .executor import fan_out
from .rrf import rrf_merge


def cache_scope(req: SearchRequest, chosen_names: list[str], effective_modes: list[str],
                rack_wide: bool) -> dict[str, Any]:
    """Scope key for the cache-aside gate (T-056): a cached answer may only be
    served to a request with the same normalized query, the same effective mode
    set, the same backend set, a limit <= the seeded one, and only a rack-wide
    search may answer a rack-wide request."""
    return {
        "query": " ".join(sorted(t for t in req.query.lower().split() if t)),
        "modes": sorted(effective_modes),
        "backends": sorted(chosen_names),
        "limit": int(req.limit),
        "rack_wide": bool(rack_wide),
    }


def explicit_search(backends: dict[str, Any], cards: dict[str, dict[str, Any]],
                    req: SearchRequest, *, budget_s: float = 2.0,
                    max_workers: int = 8, touch: bool = True) -> dict[str, Any]:
    """Run one explicit search and return the structured answer."""
    started = time.time()
    if not req.query:
        return {"error": "query required"}

    chosen = list(backends.keys())
    # rack-wide = every backend AND every mode its cards carry; a partial mode
    # request (e.g. fts only) is never rack-wide, even with backend=None
    rack_wide = req.backend is None and req.mode == "all"
    if req.backend:
        if req.backend not in backends:
            return {"error": "unknown backend %r" % req.backend,
                    "hint": "registered: %s" % ", ".join(sorted(backends))}
        chosen = [req.backend]

    carried = union_modes(cards, chosen)
    if req.mode == "all":
        effective = list(carried)
    elif req.mode not in carried:
        return {"error": "no backend carries mode %r" % req.mode,
                "hint": "available modes: %s" % (", ".join(carried) or "none")}
    else:
        effective = [req.mode]

    jobs: list[tuple[str, Any]] = []
    ran: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    for name in chosen:
        engine = backends[name]
        modes = [m for m in effective if m in ((cards.get(name) or {}).get("modes") or ())]
        if not modes:
            skipped[name] = ("mode %r not carried" % req.mode) if req.mode != "all" else "no live search modes"
            continue
        for mode in modes:
            jobs.append(("%s\x00%s" % (name, mode),
                         (lambda b=engine, m=mode: b.search(req.query, m, req.limit))))
            ran.setdefault(name, []).append(mode)

    fo = fan_out(jobs, budget_s=budget_s, max_workers=max_workers)
    runs: list[list[dict[str, Any]]] = []
    for job_name, hits in fo.results:
        bname, _sep, mode = job_name.partition("\x00")
        stamped = []
        for h in hits or []:
            h = dict(h)
            h["mode"] = mode
            h["backend"] = h.get("backend") or bname
            stamped.append(h)
        runs.append(stamped)

    errors: list[dict[str, Any]] = []
    for job_name, err in fo.errors:
        bname, _sep, mode = job_name.partition("\x00")
        errors.append({"backend": bname, "mode": mode, "error": err})
    for job_name in fo.timed_out:
        bname, _sep, mode = job_name.partition("\x00")
        errors.append({"backend": bname, "mode": mode,
                       "error": "timeout: search budget %.2fs exceeded" % budget_s})

    merged = rrf_merge(runs, req.limit)
    if touch:
        touched: dict[str, list[int]] = {}
        for hit in merged:
            if hit.get("kind") not in ("fact", "doc"):
                continue
            try:
                tid = int(hit.get("id"))
            except (TypeError, ValueError):
                continue
            touched.setdefault(str(hit.get("backend")), []).append(tid)
        for bname, ids in touched.items():
            fn = getattr(backends.get(bname), "touch", None)
            if callable(fn):
                try:
                    fn(ids)
                except Exception:  # noqa: BLE001 — heat never breaks the answer
                    pass

    return {
        "query": req.query, "mode": req.mode, "backend": req.backend,
        "ms": int((time.time() - started) * 1000),
        "results": merged, "engine_errors": errors,
        "timed_out": fo.timed_out, "ran": ran, "skipped": skipped,
        "capabilities": {"modes": carried, "backends": chosen},
        "cache_scope": cache_scope(req, chosen, effective, rack_wide),
    }
