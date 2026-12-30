"""automatic_recall.py — automatic recall flow (L2 flows).

The flow turns conversation input plus the active working memory into an
injection-ready section:

    text + active pins
        -> wm.recall (query prep + generation guard + staged search)
        -> guarded hits -> wm.publish -> wm.select -> {"section", "hits", "pins", ...}

Laws baked in here:
- Query preparation (text, active pins, last context), the generation/session
  guard, the staged search and the pinboard seeding live in WM (`wm.recall`).
  This flow adds no query logic and never reaches into pinboard internals.
- Publish is explicit in the flow: after a fresh (non-stale) recall the flow
  hands exactly the guarded hits to `wm.publish`, so a stale recall can never
  publish and the pinboard report (`published`) belongs to the flow's step.
- The search callable is INJECTED exactly once (`search_fn(query) -> hits`).
  When omitted, the flow builds the default callable over the rack: it runs
  `ltm.search_flow.explicit_search` with `touch=False` — automatic recall
  never writes heat — and hands back the answer's `results`. An answer error
  is an honest empty hit list, never an exception.
- A stale recall (a newer generation or a scope switch happened while the
  search ran) is discarded: nothing is published and the flow reports
  `stale=True` with empty `hits`, `selected` and `section`.
- The returned `section` is the selected tail block of `wm.select(policy)` —
  the text a context engine injects into the prompt.
- Result keys: `query`, `stale`, `generation`, `hits` (guarded hit dicts),
  `published` (pinboard report of the flow's publish step), `pins` (pinboard
  snapshot dicts, pins built from hits: ref/tokens/backend/content),
  `selected`, `dropped`, `section`, `hint`.
- Telemetry is best effort and never aborts a recall:
  `wm.flows.automatic_recall.runs`, `.hits`, `.stale`.
- Dispatcher path (`dispatcher` = the client's global `RecallScheduler`): the
  flow prepares the query via `wm.prepare_query`, submits the `(backend, mode)`
  candidates ONCE (`scheduler.request(session, epoch, query, candidates,
  on_result, limit=..., epoch_ok=...)`, `touch=False` lives in the client
  search seam) and returns immediately with a result dict built from the
  CURRENT pinboard (`wm.select`). The `on_result` callback publishes arriving
  hits via `wm.publish(hits)` only while `wm.epoch == epoch`; after a session
  boundary (`reset`/`bind_scope` bumps the epoch) a late result is discarded
  and counted in `wm.flows.automatic_recall.stale`. The result carries the
  extra key `dispatched` (`{"backend:mode": action}`). Without a dispatcher
  the synchronous path above is unchanged.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import SearchRequest, SelectionPolicy
from memrack_core.ltm import search_flow
from memrack_core.ltm.capabilities import union_modes
from memrack_core.wm.ops import WmOps

from .explicit_search import rack_parts

__all__ = ["M_HITS", "M_RUNS", "M_STALE", "run"]

M_RUNS = "wm.flows.automatic_recall.runs"
M_HITS = "wm.flows.automatic_recall.hits"
M_STALE = "wm.flows.automatic_recall.stale"


def _ping(counter: Callable[..., Any], name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort a recall."""
    try:
        counter(name, n)
    except Exception:
        pass


def _default_search(rack: Any, limit: int) -> Callable[[str], list[dict[str, Any]]]:
    """Default search callable over the rack: explicit search with touch=False."""
    backends, cards = rack_parts(rack)

    def search(query: str) -> list[dict[str, Any]]:
        req = SearchRequest(query=query, limit=limit)
        answer = search_flow.explicit_search(
            backends, cards, req, touch=False
        )
        results = answer.get("results") if isinstance(answer, Mapping) else None
        if not isinstance(results, list):
            return []
        return [dict(hit) for hit in results if isinstance(hit, Mapping)]

    return search


def _report(raw: Any, size: int) -> dict[str, int]:
    data = raw if isinstance(raw, Mapping) else {}
    return {
        "added": int(data.get("added", 0) or 0),
        "refreshed": int(data.get("refreshed", 0) or 0),
        "size": int(data.get("size", size) or 0),
    }


def _policy(policy: Any) -> SelectionPolicy | None:
    if isinstance(policy, SelectionPolicy):
        return policy
    if isinstance(policy, Mapping):
        return SelectionPolicy.from_dict(policy)
    return None


def _rack_candidates(rack: Any) -> list[tuple[str, str]]:
    """(backend, mode) pairs from the rack's card table (union_modes per card)."""
    if rack is None:
        return []
    _backends, cards = rack_parts(rack)
    out: list[tuple[str, str]] = []
    for name in sorted(cards):
        for mode in union_modes(cards, names=[name]):
            out.append((name, mode))
    return out


def _run_dispatched(
    rack: Any,
    wm: WmOps,
    query: Any,
    *,
    limit: int,
    policy: SelectionPolicy | Mapping[str, Any] | None,
    dispatcher: Any,
    candidates: Any,
) -> dict[str, Any]:
    """Async scheduler path: enqueue once, render the current pinboard now."""
    text = "" if query is None else str(query)
    prepared = wm.prepare_query(text)
    hint = wm.recall_engine.make_hint(text or prepared, source="recall")
    scope = wm.pinboard.scope
    session = scope.session if scope is not None else ""
    epoch = wm.epoch
    pairs = (
        [(str(backend), str(mode)) for backend, mode in candidates]
        if candidates is not None
        else _rack_candidates(rack)
    )

    def on_result(hits: Any, backend: str, mode: str, result_query: str) -> None:
        if wm.epoch != epoch:
            _ping(telemetry.counter, M_STALE)
            return
        clean = [dict(hit) for hit in (hits or []) if isinstance(hit, Mapping)]
        if not clean:
            return
        wm.publish(clean, query=result_query or prepared)
        _ping(telemetry.counter, M_HITS, len(clean))

    actions: dict[str, str] = {}
    if prepared and pairs:
        raw_actions = dispatcher.request(
            session,
            epoch,
            prepared,
            pairs,
            on_result,
            limit=limit,
            epoch_ok=lambda expected: wm.epoch == expected,
        )
        for (backend, mode), action in dict(raw_actions or {}).items():
            actions[f"{backend}:{mode}"] = str(action)
    _ping(telemetry.counter, M_RUNS)
    selected = wm.select(_policy(policy))
    return {
        "query": prepared,
        "stale": False,
        "generation": wm.generation,
        "hits": [],
        "published": {"added": 0, "refreshed": 0, "size": wm.pinboard.size},
        "pins": [pin.as_dict() for pin in wm.snapshot()],
        "selected": [pin.as_dict() for pin in selected.selected],
        "dropped": [dict(item) for item in selected.dropped],
        "section": selected.tail_block,
        "hint": hint.as_dict(),
        "dispatched": actions,
    }


def run(
    rack: Any,
    wm: WmOps,
    query: str = "",
    *,
    limit: int = 5,
    policy: SelectionPolicy | Mapping[str, Any] | None = None,
    search_fn: Callable[[str], Any] | None = None,
    dispatcher: Any = None,
    candidates: Any = None,
) -> dict[str, Any]:
    """Automatic recall -> injection section plus the guarded hits and pins."""
    if wm is None:
        raise TypeError("automatic_recall.run requires a WmOps instance")
    if dispatcher is not None:
        return _run_dispatched(
            rack,
            wm,
            query,
            limit=limit,
            policy=policy,
            dispatcher=dispatcher,
            candidates=candidates,
        )
    search = search_fn if search_fn is not None else _default_search(rack, limit)
    recalled = wm.recall(text=query, limit=limit, search_fn=search)
    _ping(telemetry.counter, M_RUNS)

    if recalled.get("stale"):
        _ping(telemetry.counter, M_STALE)
        return {
            "query": str(recalled.get("query") or ""),
            "stale": True,
            "generation": recalled.get("generation"),
            "hits": [],
            "published": _report(recalled.get("published"), wm.pinboard.size),
            "pins": list(recalled.get("pins") or []),
            "selected": [],
            "dropped": [],
            "section": "",
            "hint": dict(recalled.get("hint") or {}),
        }

    hits = list(recalled.get("hits") or [])
    _ping(telemetry.counter, M_HITS, len(hits))
    recalled_query = str(recalled.get("query") or "")
    if hits:
        published = _report(wm.publish(hits, query=recalled_query), wm.pinboard.size)
    else:
        published = {"added": 0, "refreshed": 0, "size": wm.pinboard.size}
    selected = wm.select(_policy(policy))
    return {
        "query": recalled_query,
        "stale": False,
        "generation": recalled.get("generation"),
        "hits": hits,
        "published": published,
        "pins": [pin.as_dict() for pin in wm.snapshot()],
        "selected": [pin.as_dict() for pin in selected.selected],
        "dropped": [dict(item) for item in selected.dropped],
        "section": selected.tail_block,
        "hint": dict(recalled.get("hint") or {}),
    }
