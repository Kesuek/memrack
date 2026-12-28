"""rack.py — the rack: backends plus their live cards, search and status.

`Rack` owns the member backends (`backends: dict[str, Any]`) and the Card
object derived for each of them (`cards: dict[str, Card]`, built through
`cards.card_for_backend`, so capability flags and carried modes come from the
live backend surface, never from a second truth). It carries no Hermes
import and no I/O of its own:

- `Rack(backends)`: mapping `name -> backend`, or an iterable of backends
  keyed by `backend.name`.
- `search(req, *, budget_s=2.0, max_workers=8, touch=True) -> dict`:
  delegates to `search_flow.explicit_search` with the rack's backends/cards.
- `status() -> dict`: `{"backends": sorted names, "cards": {name: card dict},
  "counts": {"backends", "cards", "search", "write", "get", "pages",
  "ingest"}}`.
- `replace_backend(name, backend) -> Card`: swaps (or adds) one member and
  rebuilds its card immediately.

Membership and cards are one shared state: a small `RLock` guards the map
writes and the paired snapshot reads, so `search`/`status` never observe a
torn (new backend, old card) pair. The lock is never held across a backend
call; search runs on a copied snapshot.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.kernel.contracts import Card, SearchRequest

from .cards import card_for_backend
from .search_flow import explicit_search

__all__ = ["Rack"]

_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_WORKERS = 8

_CAPABILITY_FIELDS = ("search", "write", "get", "pages", "ingest")


def _validated_name(name: Any) -> str:
    if not isinstance(name, str) or not name.strip():
        raise ValueError(f"invalid backend name {name!r}")
    return name.strip()


def _validated_backend(backend: Any) -> Any:
    if backend is None:
        raise ValueError("invalid backend None (expected a backend instance)")
    return backend


class Rack:
    """Membership of backends with their derived cards; explicit search + status."""

    def __init__(self, backends: Mapping[str, Any] | Iterable[Any] | None = None):
        self._lock = threading.RLock()
        self.backends: dict[str, Any] = {}
        self.cards: dict[str, Card] = {}
        if backends is None:
            return
        if isinstance(backends, Mapping):
            items = list(backends.items())
        elif isinstance(backends, Iterable) and not isinstance(
            backends, (str, bytes)
        ):
            items = [(getattr(backend, "name", None), backend) for backend in backends]
        else:
            raise TypeError(
                f"invalid rack backends {type(backends).__name__} "
                "(expected a mapping or an iterable of backends)"
            )
        for name, backend in items:
            self._register(name, backend)

    def _register(self, name: Any, backend: Any) -> Card:
        clean_name = _validated_name(name)
        clean_backend = _validated_backend(backend)
        card = card_for_backend(clean_backend)
        with self._lock:
            self.backends[clean_name] = clean_backend
            self.cards[clean_name] = card
        return card

    def _snapshot(self) -> tuple[dict[str, Any], dict[str, Card]]:
        """Consistent pair of (backends, cards) copies under the rack lock."""
        with self._lock:
            return dict(self.backends), dict(self.cards)

    def replace_backend(self, name: str, backend: Any) -> Card:
        """Swap (or add) one member and rebuild its card; returns the new card."""
        return self._register(name, backend)

    def search(
        self,
        req: SearchRequest | Mapping[str, Any],
        *,
        budget_s: float = _DEFAULT_BUDGET_S,
        max_workers: int = _DEFAULT_MAX_WORKERS,
        touch: bool = True,
    ) -> dict[str, Any]:
        """Explicit search over this rack -> SearchAnswer wire dict."""
        backends, cards = self._snapshot()
        return explicit_search(
            backends,
            cards,
            req,
            budget_s=budget_s,
            max_workers=max_workers,
            touch=touch,
        )

    def status(self) -> dict[str, Any]:
        """Rack inventory: sorted backend names, card dicts, capability counts."""
        backends, cards = self._snapshot()
        cards_dict = {
            name: card.as_dict() for name, card in sorted(cards.items())
        }
        counts: dict[str, int] = {
            "backends": len(backends),
            "cards": len(cards),
        }
        for field_name in _CAPABILITY_FIELDS:
            counts[field_name] = sum(
                1
                for card in cards.values()
                if getattr(card, field_name, False)
            )
        return {
            "backends": sorted(backends),
            "cards": cards_dict,
            "counts": counts,
        }
