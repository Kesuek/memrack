"""capabilities.py — derived backend capabilities (never declared flags).

A capability exists exactly when the backend carries the callable behind it:
search -> search(), write -> write(), get -> get(), pages -> put(),
ingest -> add_source().
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.kernel.contracts import union_modes as _kernel_union_modes

__all__ = ["CAPABILITY_METHODS", "capabilities_of", "union_modes"]

CAPABILITY_METHODS: tuple[tuple[str, str], ...] = (
    ("search", "search"),
    ("write", "write"),
    ("get", "get"),
    ("pages", "put"),
    ("ingest", "add_source"),
)


def capabilities_of(backend: Any) -> dict[str, bool]:
    """Map each capability name to whether its method is callable on `backend`."""
    return {
        name: callable(getattr(backend, method, None))
        for name, method in CAPABILITY_METHODS
    }


def union_modes(
    cards: Mapping[str, Any] | Iterable[Any],
    names: Iterable[str] | None = None,
) -> list[str]:
    """Union of the cards' carried modes, in deterministic backend-name order."""
    if isinstance(cards, Mapping):
        mapping: Mapping[str, Any] = cards
    else:
        collected: dict[str, Any] = {}
        for card in cards or ():
            if isinstance(card, Mapping):
                name = card.get("name")
            else:
                name = getattr(card, "name", None)
            if name is None:
                continue
            collected[str(name)] = card
        mapping = collected
    return _kernel_union_modes(mapping, names)
