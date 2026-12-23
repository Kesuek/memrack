"""Rack assembly for the bridge — Hermes-free, built on memrack_core.

The prototype runs the stdlib floor backend (base-db) only: it is the whole
memory when no other backend is docked (the design's baseline law). Search
runs through the core's explicit search flow, so capability routing and the
parallel executor arrive with the core instead of being reimplemented here.
"""

from __future__ import annotations

import importlib.util
from pathlib import Path
from typing import Any

try:  # packaged plugin: the core lives inside the plugin directory
    from .memrack_core.contracts import SearchRequest
    from .memrack_core.ltm.search_flow import explicit_search
except ImportError:  # repo checkout: memrack_core/ sits beside memrack_hermes/
    import sys

    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from memrack_core.contracts import SearchRequest
    from memrack_core.ltm.search_flow import explicit_search


def backend_card(backend: Any) -> dict[str, Any]:
    """The card a backend reports: static attributes plus the dynamic mode set."""
    modes: Any = None
    dynamic = getattr(backend, "card_modes", None)
    if callable(dynamic):
        try:
            modes = dynamic()
        except Exception:  # a card read never breaks the rack
            modes = None
    if not modes:
        modes = getattr(backend, "search_modes", ()) or ()
    return {
        "name": getattr(backend, "name", ""),
        "best_for": getattr(backend, "best_for", ""),
        "limits": getattr(backend, "limits", ""),
        "modes": list(modes),
    }


def _backend_file() -> Path | None:
    here = Path(__file__).resolve().parent
    for candidate in (here / "backends" / "base_db.py", here.parent / "backends" / "base_db.py"):
        if candidate.is_file():
            return candidate
    return None


def _load_backend(path: Path) -> Any:
    spec = importlib.util.spec_from_file_location("memrack_bridge_backend_" + path.stem, path)
    if spec is None or spec.loader is None:
        raise ImportError("cannot load backend module %s" % path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    factory = getattr(module, "export_backend", None)
    if not callable(factory):
        raise ImportError("backend %s has no export_backend()" % path.name)
    return factory()


class Rack:
    """Backends plus their cards, with the core search flow on top."""

    def __init__(self, backends: dict[str, Any], *, budget_s: float = 2.0):
        self.backends = dict(backends)
        self.cards = {name: backend_card(backend) for name, backend in self.backends.items()}
        self.budget_s = budget_s

    def search(self, req: SearchRequest) -> dict[str, Any]:
        # explicit search is a read: touch=False keeps recall from warming heat
        return explicit_search(self.backends, self.cards, req,
                               budget_s=self.budget_s, touch=False)

    def status(self) -> dict[str, Any]:
        return {
            "backends": sorted(self.backends),
            "cards": {name: dict(card) for name, card in self.cards.items()},
        }


def build_rack(home: Any, provider_config: dict[str, Any] | None = None) -> Rack:
    """The baseline rack: the shipped floor backend found beside the package."""
    path = _backend_file()
    if path is None:
        return Rack({})
    backend = _load_backend(path)
    backend.initialize(session_id="", hermes_home=home,
                       provider_config=dict(provider_config or {}))
    return Rack({backend.name: backend})


class RackService:
    """One rack per activation; bound to the serving profile home by setup."""

    def __init__(self) -> None:
        self._home: Path | None = None
        self._rack: Rack | None = None

    def bind(self, home: Any) -> None:
        self._home = Path(home)
        self._rack = None

    def install(self, rack: Rack) -> None:
        """Inject a rack explicitly (prototype seams and tests)."""
        self._rack = rack

    def rack(self) -> Rack:
        if self._rack is None:
            home = self._home or (Path.home() / ".hermes")
            self._rack = build_rack(home)
        return self._rack

    def search(self, query: str, *, mode: str = "all", backend: str | None = None,
               limit: int = 8) -> dict[str, Any]:
        req = SearchRequest(query=query, mode=mode, backend=backend, limit=limit)
        return self.rack().search(req)

    def status(self) -> dict[str, Any]:
        return self.rack().status()
