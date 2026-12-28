"""pinboard.py — working-memory pinboard (W1 WM).

The pinboard is a store-free, session-scoped relevance layer over already
recalled hits: every fresh hit lands here as a `Pin` with full activation and
loses `decay_per_turn` (default 1) activation per turn; a pin that re-appears
in FRESH results is refreshed; at or below `evict_at` (default 0) it is
evicted.

Laws baked in here:
- Refresh ONLY through fresh hits (`seed` / `refresh`); a pin never refreshes
  itself — `tick_turn`, `lookup`, `snapshot` and `summary` never raise
  activation (no echo chamber).
- The decay tick is cheap and NEVER skipped; only seeding is conditional.
- No store, no backend, no LTM import: pins are derived copies (`Pin` from
  `memrack_core.kernel.contracts`), the board is the only truth it has.
- Scope = session/client: binding a different session or client clears the
  board (a new conversation never inherits old pins); `reset()` clears pins,
  the turn clock and the scope.
- Everything is deterministic: insertion-ordered dicts, tuple tiebreaks, no
  set iteration leaks into output.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.kernel.contracts import (
    Pin,
    ScopeKey,
    hit_key,
    hit_tokens,
    jaccard,
    query_tokens,
)

__all__ = ["Pinboard"]

_DEFAULT_MAX_SCORE = 10
_DEFAULT_DECAY_PER_TURN = 1
_DEFAULT_MIN_SERVE_SCORE = 3
_DEFAULT_EVICT_AT = 0
_DEFAULT_MATCH_THRESHOLD = 0.5
_DEFAULT_MAX_SEED_QUERIES = 5
_DEFAULT_MAX_PINS = 64
_SNIPPET_CHARS = 160


def _hit_field(hit: Any, name: str, default: Any = None) -> Any:
    if isinstance(hit, Mapping):
        value = hit.get(name, default)
    else:
        value = getattr(hit, name, default)
    return default if value is None else value


def _pin_from_hit(hit: Any, *, activation: int, turn: int) -> Pin:
    """Build a fresh pin from a Hit / mapping / Pin (identity = hit_key unless Pin ref)."""
    if isinstance(hit, Pin):
        ref = hit.ref or hit_key(hit)
        content = hit.content or ""
        tokens = hit.tokens or hit_tokens(hit)
        return Pin(
            ref=ref,
            backend=str(hit.backend or ""),
            content=content,
            source=str(hit.source or "search"),
            activation=activation,
            relevance=float(hit.relevance or 0.0),
            turn=turn,
            tokens=tokens,
        )
    ref = hit_key(hit)
    backend = str(_hit_field(hit, "backend", ""))
    content = str(_hit_field(hit, "content", "") or _hit_field(hit, "snippet", ""))
    source = str(_hit_field(hit, "mode", "") or "search")
    relevance = float(_hit_field(hit, "score", 0.0) or 0.0)
    tokens = hit_tokens(hit)
    return Pin(
        ref=ref,
        backend=backend,
        content=content,
        source=source,
        activation=activation,
        relevance=relevance,
        turn=turn,
        tokens=tokens,
    )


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


class Pinboard:
    """Working-memory pinboard — thread-safe, scope-bound, kernel-only."""

    def __init__(
        self,
        *,
        max_score: int = _DEFAULT_MAX_SCORE,
        decay_per_turn: int = _DEFAULT_DECAY_PER_TURN,
        min_serve_score: int = _DEFAULT_MIN_SERVE_SCORE,
        evict_at: int = _DEFAULT_EVICT_AT,
        match_threshold: float = _DEFAULT_MATCH_THRESHOLD,
        max_seed_queries: int = _DEFAULT_MAX_SEED_QUERIES,
        max_pins: int = _DEFAULT_MAX_PINS,
        scope: ScopeKey | None = None,
    ) -> None:
        self._lock = threading.RLock()
        self._pins: dict[str, Pin] = {}
        self._seed_queries: dict[str, list[str]] = {}
        self._turn = 0
        self._scope: ScopeKey | None = scope
        self.max_score = int(max_score)
        self.decay_per_turn = int(decay_per_turn)
        self.min_serve_score = int(min_serve_score)
        self.evict_at = int(evict_at)
        self.match_threshold = float(match_threshold)
        self.max_seed_queries = max(0, int(max_seed_queries))
        self.max_pins = max(1, int(max_pins))
        self._evicted_total = 0
        self._evicted_tokens = 0

    # ── lifecycle ──

    @property
    def turn(self) -> int:
        with self._lock:
            return self._turn

    @property
    def size(self) -> int:
        with self._lock:
            return len(self._pins)

    @property
    def scope(self) -> ScopeKey | None:
        with self._lock:
            return self._scope

    @property
    def evicted_total(self) -> int:
        with self._lock:
            return self._evicted_total

    @property
    def evicted_count(self) -> int:
        with self._lock:
            return self._evicted_total

    @property
    def evicted_tokens(self) -> int:
        with self._lock:
            return self._evicted_tokens

    def bind_scope(self, scope: ScopeKey | None) -> int:
        """Bind the session/client scope. A changed session or client drops all pins."""
        with self._lock:
            current = self._scope
            changed = current is not None and (
                scope is None
                or scope.session != current.session
                or scope.client != current.client
            )
            cleared = 0
            if changed:
                cleared = self._drop_all()
            self._scope = scope
            return cleared

    def tick_turn(self) -> int:
        """One conversation turn elapsed: every pin loses `decay_per_turn`;
        pins at or below `evict_at` are evicted. Always runs. Returns the
        number of evicted pins."""
        with self._lock:
            self._turn += 1
            dead: list[str] = []
            for ref, pin in self._pins.items():
                pin.activation -= self.decay_per_turn
                if pin.activation <= self.evict_at:
                    dead.append(ref)
            for ref in dead:
                self._evict(ref)
            return len(dead)

    def clear(self) -> int:
        """Drop every pin (keeps the turn clock). Returns the number dropped."""
        with self._lock:
            return self._drop_all()

    def reset(self) -> int:
        """Session reset: clears pins, the turn clock and the scope."""
        with self._lock:
            cleared = self._drop_all()
            self._turn = 0
            self._scope = None
            self._evicted_total = 0
            self._evicted_tokens = 0
            return cleared

    # ── seeding / refresh (fresh hits only) ──

    def seed(self, hits: Iterable[Any] | None, query: str = "") -> dict[str, int]:
        """Feed FRESH hits in: new pins start at `max_score`, existing pins are
        refreshed to `max_score` with the fresh copy. Returns a small report."""
        q = str(query or "").strip()
        with self._lock:
            added = refreshed = 0
            for hit in hits or []:
                if hit is None:
                    continue
                fresh = _pin_from_hit(hit, activation=self.max_score, turn=self._turn)
                existing = self._pins.get(fresh.ref)
                if existing is None:
                    self._pins[fresh.ref] = fresh
                    added += 1
                else:
                    self._pins[fresh.ref] = fresh
                    refreshed += 1
                if q and self.max_seed_queries:
                    queries = self._seed_queries.get(fresh.ref, [])
                    queries = sorted(set(queries) | {q})[-self.max_seed_queries:]
                    self._seed_queries[fresh.ref] = queries
            self._evict_to_cap()
            return {"added": added, "refreshed": refreshed, "size": len(self._pins)}

    def refresh(self, hits: Iterable[Any] | None, query: str = "") -> dict[str, int]:
        """Refresh pins from fresh hits (same law as `seed`; no self-refresh)."""
        return self.seed(hits, query=query)

    # ── invalidation ──

    def invalidate_targets(
        self,
        backend: str | None = None,
        targets: Iterable[str] | None = None,
    ) -> int:
        """Target-scoped invalidation after a write (WriteCommitted).

        `backend=None, targets=None` clears everything; a backend alone drops
        that backend's pins; `targets` drops only the matching `backend:target`
        refs (optionally restricted to `backend`).
        """
        target_list = [str(t) for t in targets] if targets is not None else None
        with self._lock:
            if backend is None and not target_list:
                return self._drop_all()
            dead: list[str] = []
            for ref, pin in self._pins.items():
                if backend is not None and pin.backend != backend:
                    continue
                if target_list is None:
                    dead.append(ref)
                    continue
                for target in target_list:
                    if ref == target or ref == f"{pin.backend}:{target}":
                        dead.append(ref)
                        break
            for ref in dead:
                self._evict(ref)
            return len(dead)

    # ── serving (cache-aside gate) ──

    def lookup(self, query: str, threshold: float | None = None) -> tuple[list[Pin], float]:
        """Pins whose seed queries overlap `query` (Jaccard >= threshold) and
        still carry at least `min_serve_score`. Returns (pins, best_similarity).
        Read-only: no refresh, no store, no backend."""
        limit = self.match_threshold if threshold is None else float(threshold)
        q = query_tokens(query)
        if not q:
            return [], 0.0
        with self._lock:
            matched: list[Pin] = []
            best = 0.0
            for ref, pin in self._pins.items():
                if pin.activation < self.min_serve_score:
                    continue
                seeds = self._seed_queries.get(ref, [])
                sim = max((jaccard(q, query_tokens(sq)) for sq in seeds if sq), default=0.0)
                if sim >= limit:
                    matched.append(_copy_pin(pin))
                    best = max(best, sim)
            matched.sort(key=lambda p: (-p.activation, p.ref))
            return matched, round(best, 3)

    # ── introspection (read-only) ──

    def get(self, ref: str) -> Pin | None:
        with self._lock:
            pin = self._pins.get(str(ref))
            return _copy_pin(pin) if pin is not None else None

    def snapshot(self) -> list[Pin]:
        """Copy of every pin in insertion order (deterministic, read-only)."""
        with self._lock:
            return [_copy_pin(pin) for pin in self._pins.values()]

    def summary(self, limit: int = 12) -> dict[str, Any]:
        """The status view: surviving pins by priority with remaining activation and age."""
        with self._lock:
            pins = sorted(self._pins.values(),
                          key=lambda p: (-p.activation, -p.relevance, p.ref))
            entries = []
            for pin in pins[:max(0, int(limit))]:
                entries.append({
                    "ref": pin.ref,
                    "backend": pin.backend,
                    "source": pin.source,
                    "activation": pin.activation,
                    "relevance": pin.relevance,
                    "turn": pin.turn,
                    "age_turns": self._turn - pin.turn,
                    "tokens": pin.tokens,
                    "snippet": (pin.content or "")[:_SNIPPET_CHARS],
                })
            return {
                "turn": self._turn,
                "size": len(self._pins),
                "max_score": self.max_score,
                "min_serve_score": self.min_serve_score,
                "evict_at": self.evict_at,
                "evicted_pins": self._evicted_total,
                "evicted_tokens": self._evicted_tokens,
                "pins": entries,
            }

    # ── config wiring ──

    @classmethod
    def from_config(cls, config: Any, *, scope: ScopeKey | None = None) -> "Pinboard":
        """Build a pinboard from the wm config section (Config / WmConfig / mapping)."""
        section: Any = config
        if isinstance(config, Mapping):
            nested = config.get("wm")
            section = nested if isinstance(nested, Mapping) else config
        elif config is not None:
            section = getattr(config, "wm", config)

        def pick(name: str, default: Any) -> Any:
            if isinstance(section, Mapping):
                value = section.get(name, default)
            else:
                value = getattr(section, name, default)
            return default if value is None else value

        keep_score = int(pick("keep_score", 1))
        return cls(
            max_score=int(pick("pin_max_score", _DEFAULT_MAX_SCORE)),
            decay_per_turn=int(pick("pin_decay_per_turn", _DEFAULT_DECAY_PER_TURN)),
            min_serve_score=int(pick("min_serve_score", _DEFAULT_MIN_SERVE_SCORE)),
            evict_at=keep_score - 1,
            match_threshold=float(pick("match_threshold", _DEFAULT_MATCH_THRESHOLD)),
            max_seed_queries=int(pick("max_seed_queries", _DEFAULT_MAX_SEED_QUERIES)),
            scope=scope,
        )

    # ── internals ──

    def _evict(self, ref: str) -> None:
        pin = self._pins.pop(ref, None)
        self._seed_queries.pop(ref, None)
        if pin is not None:
            self._evicted_total += 1
            self._evicted_tokens += int(pin.tokens or 0)

    def _drop_all(self) -> int:
        count = len(self._pins)
        self._pins = {}
        self._seed_queries = {}
        return count

    def _evict_to_cap(self) -> None:
        while len(self._pins) > self.max_pins:
            victim = min(
                self._pins.values(),
                key=lambda p: (p.activation, p.relevance, p.turn, p.ref),
            )
            self._evict(victim.ref)
