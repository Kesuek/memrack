"""selection.py — WM context selection (W1 WM).

`select(pins, policy, previous=...) -> SelectionResult` turns a pin snapshot
into the stable tail block that a context engine injects into the prompt:

    snapshot -> dedupe (pin_key / hit_key) -> priority -> hysteresis
    -> token budget -> stable order -> tail block + dropped list with reasons

Laws baked in here:
- Deterministic: dicts (insertion ordered) + tuple sort keys only; no set
  iteration leaks into any output, equal inputs give byte-identical results.
- Dedupe identity is `contracts.pin_key` (a pin's ref, else the `hit_key`
  law) — the strongest copy (activation, relevance) wins, the loser is
  reported with reason `duplicate`.
- Priority is (-activation, -relevance, ref) — stable order is the same key,
  so the tail block never reshuffles between runs on the same snapshot.
- Hysteresis (default enter 4 / keep 1 from `SelectionPolicy`, overridable
  from the wm config section): a pin enters at `activation >= enter_score`;
  a pin that was selected last round (`previous`) stays down to `keep_score`.
  With `policy.hysteresis=False` every pin is admitted (budget still binds).
- Token budget is exact: a pin fits while `used + tokens <= budget_tokens`;
  pins that do not fit are dropped with reason `budget` (later smaller pins
  may still fit), `max_items` caps the selected count.
- Read-only: the snapshot pins are never mutated.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.kernel.contracts import (
    Pin,
    SelectionPolicy,
    SelectionResult,
    estimate_tokens,
    hit_key,
    hit_tokens,
    pin_key,
)

__all__ = ["select"]

_REASON_DUPLICATE = "duplicate"
_REASON_HYSTERESIS = "hysteresis"
_REASON_BUDGET = "budget"
_REASON_MAX_ITEMS = "max_items"


def _copy_pin(pin: Pin) -> Pin:
    return Pin(
        ref=pin.ref,
        backend=pin.backend,
        content=pin.content,
        source=pin.source,
        activation=pin.activation,
        relevance=pin.relevance,
        turn=pin.turn,
        tokens=pin.tokens,
    )


def _hit_pin(hit: Any) -> Pin:
    """Coerce a Hit / hit mapping into a Pin (no activation info -> 0)."""
    if isinstance(hit, Mapping):
        backend = str(hit.get("backend") or "")
        content = str(hit.get("content") or hit.get("snippet") or "")
        source = str(hit.get("mode") or "search")
        relevance = float(hit.get("score") or 0.0)
        tokens = hit_tokens(hit)
    else:
        backend = str(getattr(hit, "backend", "") or "")
        content = str(getattr(hit, "content", None) or getattr(hit, "snippet", None) or "")
        source = str(getattr(hit, "mode", None) or "search")
        relevance = float(getattr(hit, "score", 0.0) or 0.0)
        tokens = hit_tokens(hit)
    return Pin(
        ref=hit_key(hit),
        backend=backend,
        content=content,
        source=source,
        activation=0,
        relevance=relevance,
        turn=0,
        tokens=tokens,
    )


def _coerce_pin(item: Any) -> Pin | None:
    if item is None:
        return None
    if isinstance(item, Pin):
        return _copy_pin(item)
    if isinstance(item, Mapping):
        if "activation" in item or "ref" in item:
            return Pin.from_dict(item)
        return _hit_pin(item)
    if hasattr(item, "backend"):
        return _hit_pin(item)
    return None


def _stronger(candidate: Pin, current: Pin) -> bool:
    return (candidate.activation, candidate.relevance) > (current.activation, current.relevance)


def _previous_refs(previous: Any) -> tuple[str, ...]:
    if previous is None:
        return ()
    if isinstance(previous, (str, Pin, Mapping)):
        previous = [previous]
    refs: list[str] = []
    for item in previous:
        if item is None:
            continue
        if isinstance(item, str):
            refs.append(item)
        elif isinstance(item, Pin):
            refs.append(pin_key(item))
        elif isinstance(item, Mapping):
            refs.append(pin_key(item))
    return tuple(refs)


def _collapse(text: str) -> str:
    return " ".join(str(text or "").split())


def select(
    pins: Iterable[Any] | None,
    policy: SelectionPolicy | None = None,
    *,
    previous: Iterable[Any] | None = None,
) -> SelectionResult:
    """Select the WM tail block from a pin snapshot (see module docstring)."""
    active_policy = policy if isinstance(policy, SelectionPolicy) else SelectionPolicy()
    dropped: list[dict[str, str]] = []
    deduped = 0

    # 1. snapshot + dedupe (strongest copy wins, losers reported)
    unique: dict[str, Pin] = {}
    for item in pins or []:
        pin = _coerce_pin(item)
        if pin is None:
            continue
        key = pin_key(pin)
        current = unique.get(key)
        if current is None:
            unique[key] = pin
            continue
        deduped += 1
        dropped.append({"ref": key, "reason": _REASON_DUPLICATE})
        if _stronger(pin, current):
            unique[key] = pin

    # 2. priority + stable order (one deterministic key, ties by ref)
    ordered = sorted(unique.values(), key=lambda p: (-p.activation, -p.relevance, p.ref))

    # 3. hysteresis + token budget + max items
    keep_refs = set(_previous_refs(previous))
    selected: list[Pin] = []
    used_tokens = 0
    hysteresis_skips = 0
    budget = max(0, int(active_policy.budget_tokens))
    max_items = max(0, int(active_policy.max_items))
    for pin in ordered:
        if active_policy.hysteresis:
            enters = pin.activation >= active_policy.enter_score
            kept = pin.ref in keep_refs and pin.activation >= active_policy.keep_score
            if not (enters or kept):
                hysteresis_skips += 1
                dropped.append({"ref": pin.ref, "reason": _REASON_HYSTERESIS})
                continue
        if len(selected) >= max_items:
            dropped.append({"ref": pin.ref, "reason": _REASON_MAX_ITEMS})
            continue
        tokens = int(pin.tokens or 0)
        if tokens <= 0:
            tokens = estimate_tokens(pin.content or "")
        if used_tokens + tokens > budget:
            dropped.append({"ref": pin.ref, "reason": _REASON_BUDGET})
            continue
        selected.append(pin)
        used_tokens += tokens

    # 4. tail block (stable order = selection order)
    snippet_chars = max(0, int(active_policy.max_snippet_chars))
    lines: list[str] = []
    for pin in selected:
        text = _collapse(pin.content) or pin.ref
        if snippet_chars:
            text = text[:snippet_chars]
        lines.append(f"- [{pin.backend or 'memory'}] {text}")

    return SelectionResult(
        selected=selected,
        dropped=dropped,
        tail_block="\n".join(lines),
        tokens=used_tokens,
        budget_tokens=budget,
        hysteresis_skips=hysteresis_skips,
        deduped=deduped,
    )
