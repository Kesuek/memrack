"""explicit_search.py — explicit search flow (L2 flows).

The explicit-search flow is pure delegation over the LTM search API:

    rack -> (backends, cards) -> ltm.search_flow.explicit_search(...)
         -> SearchAnswer wire dict

Laws baked in here:
- No own routing, no own fan-out, no own fusion, no own cache: the LTM search
  flow owns cards-derived capability routing, the parallel fan-out budget, RRF
  and the answer form (every contract field present, None -> null). This flow
  resolves the rack's `(backends, cards)` pair and forwards `budget_s`,
  `max_workers` and `touch` unchanged.
- `touch=True` is the explicit-search default (a user-driven search writes
  heat); recall paths pass `touch=False` and steer heat themselves.
- The rack pair is read as one consistent snapshot when the rack offers one
  (`_snapshot()`), otherwise from its `backends` / `cards` attributes.
- Telemetry is best effort and never aborts a search:
  `ltm.flows.explicit_search.runs` and `ltm.flows.explicit_search.hits`.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, Callable

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import SearchRequest
from memrack_core.ltm import search_flow

__all__ = ["M_HITS", "M_RUNS", "rack_parts", "run"]

M_RUNS = "ltm.flows.explicit_search.runs"
M_HITS = "ltm.flows.explicit_search.hits"

_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_WORKERS = 8


def _ping(counter: Callable[..., Any], name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort a search."""
    try:
        counter(name, n)
    except Exception:
        pass


def rack_parts(rack: Any) -> tuple[dict[str, Any], dict[str, Any]]:
    """The rack's `(backends, cards)` pair; one consistent snapshot when offered."""
    snapshot = getattr(rack, "_snapshot", None)
    if callable(snapshot):
        backends, cards = snapshot()
        return dict(backends or {}), dict(cards or {})
    backends = getattr(rack, "backends", None)
    cards = getattr(rack, "cards", None)
    if backends is None or cards is None:
        raise TypeError(
            "rack must expose backends + cards mappings (or a _snapshot() pair), "
            f"got {type(rack).__name__}"
        )
    return dict(backends), dict(cards)


def run(
    rack: Any,
    req: SearchRequest | Mapping[str, Any],
    *,
    budget_s: float = _DEFAULT_BUDGET_S,
    max_workers: int = _DEFAULT_MAX_WORKERS,
    touch: bool = True,
) -> dict[str, Any]:
    """Explicit search over the rack -> SearchAnswer wire dict (pure delegation)."""
    backends, cards = rack_parts(rack)
    answer = search_flow.explicit_search(
        backends,
        cards,
        req,
        budget_s=budget_s,
        max_workers=max_workers,
        touch=touch,
    )
    _ping(telemetry.counter, M_RUNS)
    if isinstance(answer, Mapping):
        results = answer.get("results")
        if isinstance(results, list):
            _ping(telemetry.counter, M_HITS, len(results))
    return answer
