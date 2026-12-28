"""context_selection.py — context selection flow (L2 flows).

    wm.snapshot() -> wm.select(policy) -> {"tail_block", "selected", "dropped", ...}

Laws baked in here:
- All selection law (dedupe, priority, hysteresis, exact token budget, stable
  order) lives in WM `selection.select`; this flow forwards the policy and
  shapes the wire dict (the `SelectionResult` dict form: `tail_block`,
  `selected`, `dropped`, `tokens`, `budget_tokens`, `hysteresis_skips`,
  `deduped`).
- Request-only: a selection request reads the pinboard snapshot and never
  decays, publishes, evicts or advances the turn — the pinboard history is
  unchanged by the request. The only WM state a request moves is the
  hysteresis memory (`previous` selected refs), which is selection's own
  input.
- Deterministic: the same snapshot + policy gives a byte-identical tail block
  and the same dropped list.
- Telemetry is best effort and never aborts a selection:
  `wm.flows.context_selection.runs`.
"""

from __future__ import annotations

from collections.abc import Callable, Mapping
from typing import Any

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import SelectionPolicy
from memrack_core.wm.ops import WmOps

__all__ = ["M_RUNS", "run"]

M_RUNS = "wm.flows.context_selection.runs"


def _ping(counter: Callable[..., Any], name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort a selection."""
    try:
        counter(name, n)
    except Exception:
        pass


def _policy(policy: Any) -> SelectionPolicy | None:
    if isinstance(policy, SelectionPolicy):
        return policy
    if isinstance(policy, Mapping):
        return SelectionPolicy.from_dict(policy)
    return None


def run(
    wm: WmOps,
    policy: SelectionPolicy | Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Select the WM tail block for this request -> SelectionResult wire dict."""
    if wm is None:
        raise TypeError("context_selection.run requires a WmOps instance")
    result = wm.select(_policy(policy))
    _ping(telemetry.counter, M_RUNS)
    return result.as_dict()
