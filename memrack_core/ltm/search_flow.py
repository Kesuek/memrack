"""search_flow.py — explicit search: card-derived routing, parallel fan-out, RRF.

`explicit_search(backends, cards, req, *, budget_s=2.0, max_workers=8, touch=True)`
is the one explicit-search path of the rack. It returns a `SearchAnswer` as a
dict (`SearchAnswer.as_dict()` wire: every contract field present, None->null).

Routing law: capabilities come ONLY from the cards (`union_modes`), never
from a hardcoded mode tuple. `mode="all"` fans out the union of the modes the
chosen cards carry; an explicitly requested mode that no chosen card carries
is an honest error (`error` + `hint` + `error_kind`), never a silent zero. A
targeted `backend` that is unknown, or that does not carry the requested
mode, is an honest error too.

Fan-out law: one executor job per (backend, mode), run in parallel under one
total time budget. Every returned hit gets its `"mode"` stamped; an engine
reporting `_vec_backlog` inside a hit surfaces as the answer's `vec_backlog`
(the key is stripped, never fused). Engine failures are isolated: they land
in `engine_errors` (`{backend, mode, error}`) while the other jobs deliver.
With `touch=True` the returned hits' integer ids are handed to the backend's
`touch(ids)` (errors isolated and logged only; recall paths pass
`touch=False` and steer heat themselves).

`cache_scope(req, chosen_names, effective_modes, rack_wide)` is the field law
of the answer's cache key: normalized query, sorted modes/backends, limit,
rack_wide.

`rack_status_slot(cards, ran=None, skipped=None, engine_errors=None,
reason=None)` builds the lean rack-status slot: per card its modes plus
`participation` for this query (`searched` | `skipped` + short reason | `gap`
for an engine_errors entry), deterministic sorted-name order, no card texts.
"""

from __future__ import annotations

import time
from collections.abc import Mapping
from typing import Any

from memrack_core.kernel.contracts import (
    MODE_ALL,
    Hit,
    SearchAnswer,
    SearchRequest,
)
from memrack_core.kernel.log import get_logger

from .capabilities import union_modes
from .executor import fan_out
from .rrf import rrf_merge

__all__ = ["cache_scope", "explicit_search", "rack_status_slot"]

_LOG = get_logger("ltm.search_flow")

_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_WORKERS = 8
_HINT_EMPTY_QUERY = (
    "What are you looking for? One keyword is enough, e.g. 'Relay Port'"
)


def _modes_of(card: Any) -> list[str]:
    """Modes carried by one card (Card object or mapping), order-preserving."""
    if card is None:
        return []
    if isinstance(card, Mapping):
        raw = card.get("modes") or []
    else:
        raw = getattr(card, "modes", None) or []
    return list(dict.fromkeys(str(mode) for mode in raw if mode))


def rack_status_slot(
    cards: Mapping[str, Any],
    ran: Mapping[str, Any] | None = None,
    skipped: Mapping[str, str] | str | None = None,
    engine_errors: Any = None,
    reason: str | None = None,
) -> dict[str, Any]:
    """Lean rack-status slot: modes + participation for this query, sorted names."""
    ran_map = ran if isinstance(ran, Mapping) else {}
    skipped_map = skipped if isinstance(skipped, Mapping) else {}
    whole_reason = skipped if isinstance(skipped, str) else None
    if whole_reason is not None:
        base_reason = whole_reason
    elif reason is None or isinstance(reason, str):
        base_reason = reason
    else:
        base_reason = str(reason)
    err_names = {
        entry.get("backend")
        for entry in (engine_errors or [])
        if isinstance(entry, Mapping)
    }
    out: dict[str, Any] = {}
    for name in sorted(cards):
        entry: dict[str, Any] = {"modes": _modes_of(cards[name])}
        if name in err_names:
            entry["participation"] = "gap"
        elif ran_map.get(name):
            entry["participation"] = "searched"
        else:
            entry["participation"] = "skipped"
            if base_reason:
                entry["reason"] = base_reason
            elif name in skipped_map:
                entry["reason"] = skipped_map[name]
        out[name] = entry
    return out


def cache_scope(
    req: SearchRequest,
    chosen_names: Any,
    effective_modes: Any,
    rack_wide: bool,
) -> dict[str, Any]:
    """Cache-key field law: normalized query, sorted modes/backends, limit, rack_wide."""
    return req.cache_scope(
        backends=list(chosen_names or ()),
        modes=list(effective_modes or ()),
        rack_wide=rack_wide,
    )


def _elapsed_ms(started: float) -> int:
    return int((time.monotonic() - started) * 1000)


def _error_answer(
    req: SearchRequest,
    started: float,
    *,
    error: str,
    error_kind: str,
    hint: str,
    rack_status: dict[str, Any],
) -> dict[str, Any]:
    return SearchAnswer(
        query=req.query,
        mode=req.mode,
        backend=req.backend,
        ms=_elapsed_ms(started),
        error=error,
        error_kind=error_kind,
        hint=hint,
        rack_status=rack_status,
    ).as_dict()


def _make_job(backend: Any, query: str, mode: str, limit: int):
    """One executor job: search one (backend, mode), stamp mode, pop backlog."""

    def job():
        raw_hits = backend.search(query, mode, limit) or []
        hits: list[dict[str, Any]] = []
        backlog = 0
        for raw in raw_hits:
            if isinstance(raw, Hit):
                hit = raw.to_dict()
            elif isinstance(raw, Mapping):
                hit = dict(raw)
            else:
                raise TypeError(
                    f"engine returned a non-mapping hit: {type(raw).__name__}"
                )
            hit["mode"] = mode
            try:
                backlog = max(backlog, int(hit.pop("_vec_backlog", 0) or 0))
            except (TypeError, ValueError):
                hit.pop("_vec_backlog", None)
            hits.append(hit)
        return hits, backlog

    return job


def _touch_hits(backends: Mapping[str, Any], merged: list[dict[str, Any]]) -> None:
    """touch(ids) per backend for merged hits carrying an int id; errors isolated."""
    grouped: dict[str, list[int]] = {}
    for hit in merged:
        tid = hit.get("id")
        if isinstance(tid, int) and not isinstance(tid, bool):
            name = hit.get("backend")
            grouped.setdefault(name, []).append(tid)
    for name in sorted(grouped):
        backend = backends.get(name)
        fn = getattr(backend, "touch", None)
        if not callable(fn):
            continue
        try:
            fn(grouped[name])
        except Exception as exc:  # heat is a report basis, never breaks an answer
            _LOG.warning(
                "memrack touch failed (backend %s): %s: %s",
                name,
                type(exc).__name__,
                exc,
            )


def explicit_search(
    backends: Mapping[str, Any],
    cards: Mapping[str, Any],
    req: SearchRequest | Mapping[str, Any],
    *,
    budget_s: float = _DEFAULT_BUDGET_S,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    touch: bool = True,
) -> dict[str, Any]:
    """Explicit search over the rack -> SearchAnswer wire dict."""
    started = time.monotonic()
    backends_map = dict(backends or {})
    cards_map = dict(cards or {})
    if not isinstance(req, SearchRequest):
        if isinstance(req, Mapping):
            req = SearchRequest.from_dict(req)
        else:
            raise TypeError(
                f"invalid search request {type(req).__name__} (expected SearchRequest)"
            )

    names = sorted(backends_map)
    if not req.query:
        return _error_answer(
            req,
            started,
            error="query required",
            error_kind="empty_query",
            hint=_HINT_EMPTY_QUERY,
            rack_status=rack_status_slot(cards_map, skipped="rejected: query required"),
        )

    chosen = names
    if req.backend is not None:
        if req.backend not in backends_map:
            return _error_answer(
                req,
                started,
                error="unknown backend %r" % req.backend,
                error_kind="unknown_backend",
                hint="registered: %s" % ", ".join(names),
                rack_status=rack_status_slot(
                    cards_map,
                    skipped="not requested (backend %r unknown)" % req.backend,
                ),
            )
        chosen = [req.backend]

    carried = union_modes(cards_map, names=names)
    if req.mode != MODE_ALL and req.mode not in carried:
        return _error_answer(
            req,
            started,
            error="no backend carries mode %r" % req.mode,
            error_kind="unknown_mode",
            hint="available modes: %s" % (", ".join(carried) or "none"),
            rack_status=rack_status_slot(
                cards_map, skipped="requested mode %r not carried" % req.mode
            ),
        )

    jobs: list[Any] = []
    job_meta: list[tuple[str, str]] = []
    ran: dict[str, list[str]] = {}
    skipped: dict[str, str] = {}
    effective_modes: list[str] = []
    for name in chosen:
        backend = backends_map[name]
        card_modes = _modes_of(cards_map.get(name))
        if req.mode == MODE_ALL:
            modes = list(card_modes)
            if not modes:
                if req.backend is not None:
                    return _error_answer(
                        req,
                        started,
                        error="backend %r does not carry mode %r" % (name, req.mode),
                        error_kind="mode_not_carried",
                        hint="available modes: %s" % (", ".join(card_modes) or "none"),
                        rack_status=rack_status_slot(
                            cards_map,
                            skipped={
                                name: "requested mode %r not carried" % req.mode
                            },
                        ),
                    )
                skipped[name] = "no live search modes"
                continue
        else:
            if req.mode not in card_modes:
                if req.backend is not None:
                    return _error_answer(
                        req,
                        started,
                        error="backend %r does not carry mode %r" % (name, req.mode),
                        error_kind="mode_not_carried",
                        hint="available modes: %s" % (", ".join(card_modes) or "none"),
                        rack_status=rack_status_slot(
                            cards_map,
                            skipped={
                                name: "requested mode %r not carried" % req.mode
                            },
                        ),
                    )
                skipped[name] = "mode %r not carried" % req.mode
                continue
            modes = [req.mode]
        for mode in modes:
            jobs.append(_make_job(backend, req.query, mode, req.limit))
            job_meta.append((name, mode))
            if mode not in effective_modes:
                effective_modes.append(mode)

    fan = fan_out(jobs, budget_s=budget_s, max_workers=max_workers)
    errors_by_index = {entry["index"]: entry for entry in fan.errors}
    runs: list[list[dict[str, Any]]] = []
    engine_errors: list[dict[str, str]] = []
    vec_backlog = 0
    for index, (name, mode) in enumerate(job_meta):
        failure = errors_by_index.get(index)
        if failure is not None:
            engine_errors.append(
                {"backend": name, "mode": mode, "error": failure["error"]}
            )
            continue
        hits, backlog = fan.results[index]
        vec_backlog = max(vec_backlog, backlog)
        runs.append(hits)
        ran.setdefault(name, []).append(mode)

    merged = rrf_merge(runs, req.limit)
    if touch:
        _touch_hits(backends_map, merged)

    rack_wide = req.backend is None and req.mode == MODE_ALL
    scope = cache_scope(req, chosen, effective_modes, rack_wide)
    hint: str | None = None
    if not merged and not engine_errors:
        hint = "0 results."
        if req.backend:
            hint += (
                " Only %r was searched — try backend=None for the whole rack."
                % req.backend
            )
        hint += " Try mode 'vec' (paraphrases) or 'pointers' (directory);"
        hint += " broader phrasing helps too."

    return SearchAnswer(
        query=req.query,
        mode=req.mode,
        backend=req.backend,
        ms=_elapsed_ms(started),
        results=merged,
        engine_errors=engine_errors,
        cached=False,
        cache_scope=scope,
        buffer=None,
        hint=hint,
        vec_backlog=vec_backlog,
        rack_status=rack_status_slot(
            cards_map,
            ran=ran,
            skipped=skipped,
            engine_errors=engine_errors,
            reason=("only %r was targeted" % req.backend) if req.backend else None,
        ),
        cards=None,
        error=None,
        error_kind=None,
    ).as_dict()
