"""WM pinboard — the working-memory evolution of the SessionBuffer (buffer.py).

What carries over from the SessionBuffer (verified v0.12.0):
  * every fresh hit lands with MAX_SCORE (10) and loses 1 point per turn;
  * refresh happens ONLY through fresh backend results — never because a pin
    sits on the board (no echo chamber);
  * below MIN_SERVE_SCORE (3) a pin is no longer served;
  * no heat is touched here, no fan-out runs here, no store exists here — a pin
    is a reference to a hit, not a copy of truth; the pinboard is NOT a rack
    backend.

What is new (dev stage, T-056/T-059):
  * scope-bound: one Pinboard belongs to one ScopeKey;
  * each pin remembers the COVERAGE of the seeding search (modes, rack_wide,
    limit) so a cache-served answer can never claim coverage it does not have;
  * ``lookup`` slices to the caller's limit and only serves pins whose coverage
    includes the request (a fts-seeded pin never answers a rack-wide search).
"""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any

from ..contracts import ScopeKey, hit_key, hit_tokens, jaccard, query_tokens

MAX_SCORE = 10
DECAY_PER_TURN = 1
MIN_SERVE_SCORE = 3
DEFAULT_MATCH_THRESHOLD = 0.5
MAX_SEED_QUERIES = 5


@dataclass
class Pin:
    key: str
    hit: dict[str, Any]
    score: int = MAX_SCORE
    age_turns: int = 0
    refreshes: int = 0
    created_turn: int = 0
    last_refresh_turn: int = 0
    tokens: int = 0
    seed_queries: set[str] = field(default_factory=set)
    coverage: frozenset[str] = frozenset()
    rack_wide: bool = False
    seeded_limit: int = 0

    def view(self) -> dict[str, Any]:
        h = self.hit
        return {
            "key": self.key, "backend": h.get("backend"), "kind": h.get("kind"),
            "target": h.get("target"), "source_ref": h.get("source_ref"),
            "content": h.get("content") or "", "snippet": h.get("snippet"),
            "score": self.score, "age_turns": self.age_turns,
            "refreshes": self.refreshes, "created_turn": self.created_turn,
            "last_refresh_turn": self.last_refresh_turn, "tokens": self.tokens,
            "coverage": sorted(self.coverage), "rack_wide": self.rack_wide,
            "seeded_limit": self.seeded_limit,
        }


class Pinboard:
    """Turn-coupled relevance board for one scope. Thread-safe (a tick may
    arrive from the manager's turn thread while a selection reads)."""

    def __init__(self, scope: ScopeKey | None = None, *,
                 match_threshold: float = DEFAULT_MATCH_THRESHOLD) -> None:
        self.scope = scope or ScopeKey()
        self._match_threshold = float(match_threshold)
        self._lock = threading.RLock()
        self._pins: dict[str, Pin] = {}
        self._turn = 0
        self.evicted_total = 0

    # ── lifecycle ──────────────────────────────────────────────────────────

    @property
    def turn(self) -> int:
        with self._lock:
            return self._turn

    def advance_turn(self) -> int:
        """One conversation turn elapsed: every pin loses DECAY_PER_TURN, a pin
        reaching 0 is evicted. ALWAYS runs — decay must move honestly even when
        nothing was seeded."""
        with self._lock:
            self._turn += 1
            dead = [k for k, p in self._pins.items() if p.score - DECAY_PER_TURN <= 0]
            for k in dead:
                del self._pins[k]
            for p in self._pins.values():
                p.score -= DECAY_PER_TURN
                p.age_turns += 1
            self.evicted_total += len(dead)
            return len(dead)

    def clear(self) -> int:
        with self._lock:
            n = len(self._pins)
            self._pins.clear()
            return n

    def invalidate_backend(self, backend: str) -> int:
        """A write to a backend makes its buffered copies untrustworthy."""
        with self._lock:
            dead = [k for k, p in self._pins.items()
                    if (p.hit.get("backend") or "") == backend]
            for k in dead:
                del self._pins[k]
            return len(dead)

    # ── seeding (fresh backend results only) ───────────────────────────────

    def seed(self, hits: list[dict[str, Any]], query: str, *, coverage: frozenset[str] | set[str],
             rack_wide: bool, limit: int) -> dict[str, int]:
        q = str(query or "").strip()
        cov = frozenset(coverage or ())
        with self._lock:
            added = refreshed = 0
            for hit in hits or []:
                key = hit_key(hit)
                pin = self._pins.get(key)
                if pin is None:
                    pin = Pin(key=key, hit=dict(hit), created_turn=self._turn,
                              last_refresh_turn=self._turn, tokens=hit_tokens(hit),
                              seed_queries={q} if q else set(),
                              coverage=cov, rack_wide=bool(rack_wide),
                              seeded_limit=int(limit))
                    self._pins[key] = pin
                    added += 1
                else:
                    pin.score = MAX_SCORE
                    pin.hit = dict(hit)
                    pin.age_turns = 0
                    pin.refreshes += 1
                    pin.last_refresh_turn = self._turn
                    pin.tokens = hit_tokens(hit)
                    # coverage widens: a later, broader fresh search upgrades the pin
                    pin.coverage = pin.coverage | cov
                    pin.rack_wide = pin.rack_wide or bool(rack_wide)
                    pin.seeded_limit = max(pin.seeded_limit, int(limit))
                    if q:
                        pin.seed_queries.add(q)
                        if len(pin.seed_queries) > MAX_SEED_QUERIES:
                            pin.seed_queries = set(sorted(pin.seed_queries)[-MAX_SEED_QUERIES:])
                    refreshed += 1
            return {"added": added, "refreshed": refreshed, "size": len(self._pins)}

    # ── serving (scope-aware cache-aside gate) ─────────────────────────────

    def _covers(self, pin: Pin, *, mode: str, rack_wide: bool) -> bool:
        if mode == "all":
            return pin.rack_wide
        return mode in pin.coverage

    def lookup(self, query: str, *, mode: str = "all", rack_wide: bool = True,
               limit: int = 8, threshold: float | None = None) -> tuple[list[Pin], float]:
        """Pins whose seed queries overlap ``query`` AND whose seeding coverage
        covers the request. Returned list is sorted, capped at ``limit``."""
        thr = self._match_threshold if threshold is None else threshold
        q = query_tokens(query)
        cap = max(1, min(int(limit or 1), 32))
        if not q:
            return [], 0.0
        with self._lock:
            matched: list[Pin] = []
            best = 0.0
            for pin in self._pins.values():
                if pin.score < MIN_SERVE_SCORE:
                    continue
                if not self._covers(pin, mode=mode, rack_wide=rack_wide):
                    continue
                sim = max((jaccard(q, query_tokens(sq)) for sq in pin.seed_queries if sq), default=0.0)
                if sim >= thr:
                    matched.append(pin)
                    best = max(best, sim)
            matched.sort(key=lambda p: (-p.score, p.key))
            return matched[:cap], round(best, 3)

    # ── introspection ──────────────────────────────────────────────────────

    def snapshot(self) -> list[dict[str, Any]]:
        """Read-only view for selection/telemetry: every surviving pin."""
        with self._lock:
            pins = sorted(self._pins.values(), key=lambda p: (-p.score, p.key))
            return [p.view() for p in pins]

    def summary(self, limit: int = 12) -> dict[str, Any]:
        snap = self.snapshot()
        return {
            "scope": self.scope.as_dict(), "turn": self.turn,
            "size": len(snap), "max_score": MAX_SCORE,
            "min_serve_score": MIN_SERVE_SCORE, "decay_per_turn": DECAY_PER_TURN,
            "evicted_total": self.evicted_total,
            "entries": snap[:limit],
        }
