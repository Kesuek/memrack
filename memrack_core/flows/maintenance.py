"""maintenance.py — memory maintenance flow (L2 flows).

One finished turn runs the working-memory maintenance, in this order:

    decay tick (always) -> refresh from fresh hits -> optional ingest trigger
    -> telemetry counters

Laws baked in here:
- The decay tick ALWAYS runs (`wm.advance_turn`): a turn without fresh hits
  still loses activation and evicts dead pins. Only the refresh is
  conditional.
- Refresh only through fresh hits carried by `turn_result` (`{"hits": [...],
  "query": "..."}`, mapping or attribute access): a turn without hits never
  refreshes a pin (no echo chamber).
- Ingest is an INJECTED zero-argument callable `ingest_fn()`: the flow never
  imports an ingester. A raising `ingest_fn` is isolated (logged, counted,
  reported in the result) and never aborts the maintenance turn.
- Deterministic and synchronous: no threads, no timers.
- Telemetry goes through a sink with `counter(name, n)` — the shared kernel
  registry when `telemetry` is omitted, the injected sink otherwise. Names:
  `wm.flows.maintenance.runs`, `.pins_evicted`, `.refreshed`, `.ingest`,
  `.ingest_errors`. A failing sink never aborts maintenance.
- Result keys: `turn`, `decay` (advance_turn report), `refresh` (pinboard
  report or None), `ingest` (`{ran, ok, error, result}`), `pins` (board size
  after the turn).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from memrack_core.kernel import telemetry as kernel_telemetry
from memrack_core.kernel.log import get_logger
from memrack_core.wm.ops import WmOps

__all__ = [
    "M_INGEST",
    "M_INGEST_ERRORS",
    "M_PINS_EVICTED",
    "M_REFRESHED",
    "M_RUNS",
    "run",
]

M_RUNS = "wm.flows.maintenance.runs"
M_PINS_EVICTED = "wm.flows.maintenance.pins_evicted"
M_REFRESHED = "wm.flows.maintenance.refreshed"
M_INGEST = "wm.flows.maintenance.ingest"
M_INGEST_ERRORS = "wm.flows.maintenance.ingest_errors"

_LOG = get_logger("flows.maintenance")


def _ping(sink: Any, name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort maintenance."""
    counter = getattr(sink, "counter", None)
    if not callable(counter):
        return
    try:
        counter(name, n)
    except Exception:
        pass


def _turn_hits(turn_result: Any) -> tuple[list[Any] | None, str]:
    """Fresh hits + query of the finished turn (mapping or attribute access)."""
    if turn_result is None:
        return None, ""
    if isinstance(turn_result, Mapping):
        hits = turn_result.get("hits")
        query = turn_result.get("query")
    else:
        hits = getattr(turn_result, "hits", None)
        query = getattr(turn_result, "query", None)
    if hits is None:
        return None, str(query or "")
    return list(hits), str(query or "")


def run(
    wm: WmOps,
    *,
    turn_result: Any = None,
    ingest_fn: Any = None,
    telemetry: Any = None,
) -> dict[str, Any]:
    """Turn finished: decay, refresh, optional ingest, telemetry counters."""
    if wm is None:
        raise TypeError("maintenance.run requires a WmOps instance")
    sink = kernel_telemetry if telemetry is None else telemetry

    decay = wm.advance_turn()
    _ping(sink, M_RUNS)
    if decay.get("evicted"):
        _ping(sink, M_PINS_EVICTED, decay["evicted"])

    hits, query = _turn_hits(turn_result)
    refresh: dict[str, int] | None = None
    if hits:
        refresh = wm.publish(hits, query=query)
        if refresh.get("refreshed"):
            _ping(sink, M_REFRESHED, refresh["refreshed"])

    ingest: dict[str, Any] = {"ran": False, "ok": None, "error": None, "result": None}
    if ingest_fn is not None:
        ingest["ran"] = True
        try:
            if not callable(ingest_fn):
                raise TypeError(
                    f"ingest_fn must be callable, got {type(ingest_fn).__name__}"
                )
            ingest["result"] = ingest_fn()
            ingest["ok"] = True
            _ping(sink, M_INGEST)
        except Exception as exc:
            ingest["ok"] = False
            ingest["error"] = f"{type(exc).__name__}: {exc}"
            _ping(sink, M_INGEST_ERRORS)
            _LOG.warning("memrack maintenance ingest failed: %s", ingest["error"])

    return {
        "turn": decay.get("turn", 0),
        "decay": decay,
        "refresh": refresh,
        "ingest": ingest,
        "pins": wm.pinboard.size,
    }
