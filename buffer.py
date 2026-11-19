"""Session warm buffer (T-05x, the memrack × Context idea, stage B).

An in-memory, session-scoped relevance layer over already-recalled hits:
every hit that comes back from a real backend search lands here with a
score of 10 and loses 1 point per turn; a hit that re-appears in FRESH
backend results regains its points; at 0 it is evicted. The buffer is a
COPY layer — it has no store, no truth of its own (Floor-Gesetz: derived,
turn-coupled indexes never live on the base plate, and a copy layer is
never a rack backend: it would double-count targets in the RRF merge).

Laws baked in here:
- Re-find ONLY through fresh backend results (never because an entry sits
  in the buffer — an echo chamber would immortalize its own top hits).
- A cache-served answer is marked ``cached`` and carries the entries'
  remaining scores; it may lag store state (writes invalidate).
- The decay tick is cheap and NEVER skipped; only seeding is conditional.
- No heat is touched from the buffer (heat burns via the real search path
  only) and no fan-out runs from the buffer (buffer_read is read-only
  introspection, never a search substitute).
"""

import re
import threading


_TOKEN = re.compile(r"[\w\-]+", re.UNICODE)
"""Match vocabulary for the seed-query similarity gate (Jaccard over
lowercased word tokens, length > 1 — deterministic, no embeddings)."""

MAX_SCORE = 10
"""Every (re-)found entry starts here and decays 1 point per turn."""

MIN_SERVE_SCORE = 3
"""A zombie guard: entries below this score are shown by buffer_read but
are no longer SERVED as search results (they are about to die anyway)."""

DEFAULT_MATCH_THRESHOLD = 0.5
"""Minimum Jaccard overlap between an incoming query and an entry's seed
queries for the cache-aside gate to serve the entry."""


def _tokens(text):
    return {t.lower() for t in _TOKEN.findall(text or "") if len(t) > 1}


def hit_key(hit):
    """The buffer's identity convention — mirrors the RRF merge's per-target
    key (backend + target, backend-anchored content fallback) so a buffered
    hit and a fresh hit for the same row collapse onto one entry."""
    target = hit.get("target")
    if target is None or str(target).strip() == "":
        return "%s:content:%s" % (str(hit.get("backend") or ""),
                                  hit.get("content") or "")
    return "%s:%s" % (hit.get("backend"), target)


class SessionBuffer:
    """The decay-scored session buffer. Thread-safe (the tick may arrive
    from the manager's turn thread while a tool call reads)."""

    def __init__(self, match_threshold=DEFAULT_MATCH_THRESHOLD):
        self._lock = threading.Lock()
        self._entries: dict = {}          # key -> entry dict
        self._turn = 0                    # ticks since buffer creation
        self._match_threshold = float(match_threshold)

    # ── lifecycle ──

    @property
    def turn(self) -> int:
        with self._lock:
            return self._turn

    def tick_turn(self) -> int:
        """One conversation turn elapsed: every entry loses 1 point, 0 is
        evicted. ALWAYS runs (never skipped — scores must move honestly
        with the conversation even when no seeding happens). Returns the
        number of evicted entries."""
        with self._lock:
            self._turn += 1
            dead = [k for k, e in self._entries.items() if e["score"] - 1 <= 0]
            for k in dead:
                del self._entries[k]
            for e in self._entries.values():
                e["score"] -= 1
                e["age_turns"] += 1
            return len(dead)

    def clear(self) -> int:
        """Full invalidation (writes, membership deltas, dock changes)."""
        with self._lock:
            n = len(self._entries)
            self._entries = {}
            return n

    # ── seeding / refresh ──

    def seed(self, hits, query) -> dict:
        """Feed FRESH backend results in: existing entries regain MAX_SCORE
        (re-found), new ones start at MAX_SCORE. The seed query rides on the
        entry (bounded) for the similarity gate. Returns a small report."""
        q = str(query or "").strip()
        with self._lock:
            added = refreshed = 0
            for hit in hits or []:
                key = hit_key(hit)
                entry = self._entries.get(key)
                if entry is None:
                    self._entries[key] = {
                        "hit": dict(hit),
                        "score": MAX_SCORE,
                        "age_turns": 0,
                        "seed_queries": {q} if q else set(),
                    }
                    added += 1
                else:
                    entry["score"] = MAX_SCORE
                    entry["hit"] = dict(hit)          # fresh copy wins
                    entry["age_turns"] = 0
                    if q:
                        entry["seed_queries"].add(q)
                        # bound the seed-query memory per entry
                        if len(entry["seed_queries"]) > 5:
                            entry["seed_queries"] = set(
                                sorted(entry["seed_queries"])[-5:])
                    refreshed += 1
            return {"added": added, "refreshed": refreshed,
                    "size": len(self._entries)}

    def invalidate_targets(self, backend=None) -> int:
        """Target-scoped invalidation after a write: a write to a backend
        makes THAT backend's buffered copies untrustworthy (the write path
        calls this with the backend name; None clears everything)."""
        with self._lock:
            if backend is None:
                n = len(self._entries)
                self._entries = {}
                return n
            dead = [k for k, e in self._entries.items()
                    if (e["hit"].get("backend") or "") == backend]
            for k in dead:
                del self._entries[k]
            return len(dead)

    # ── serving (cache-aside) ──

    def lookup(self, query, threshold=None):
        """Cache-aside gate: the entries whose seed queries overlap the
        incoming query (Jaccard >= threshold) and still carry at least
        MIN_SERVE_SCORE. Returns (entries, best_similarity) — entries is
        [] when nothing matches well enough. NO fan-out runs here and NO
        store is consulted: the caller marks the answer ``cached``."""
        threshold = self._match_threshold if threshold is None else threshold
        q = _tokens(query)
        if not q:
            return [], 0.0
        with self._lock:
            matched, best = [], 0.0
            for e in self._entries.values():
                if e["score"] < MIN_SERVE_SCORE:
                    continue
                sim = max((self._jaccard(q, _tokens(sq))
                           for sq in e["seed_queries"] if sq), default=0.0)
                if sim >= threshold:
                    matched.append(e)
                    best = max(best, sim)
            matched.sort(key=lambda e: (-e["score"], str(e["hit"].get("target"))))
            return matched, round(best, 3)

    @staticmethod
    def _jaccard(a, b):
        if not a or not b:
            return 0.0
        inter = len(a & b)
        if not inter:
            return 0.0
        return inter / len(a | b)

    # ── introspection ──

    def summary(self, limit=12):
        """The buffer_read/status view: every surviving entry with its
        remaining score and age — the obsolescence view (low score = was
        hot, is no longer) and the dig-hint view (persistently high score
        = a topic that keeps coming back). Read-only, no side effects."""
        with self._lock:
            entries = sorted(self._entries.values(),
                             key=lambda e: (-e["score"],
                                            str(e["hit"].get("target"))))
            out = []
            for e in entries[:limit]:
                h = e["hit"]
                out.append({
                    "backend": h.get("backend"), "kind": h.get("kind"),
                    "target": h.get("target"), "score": e["score"],
                    "age_turns": e["age_turns"],
                    "snippet": (h.get("snippet") or h.get("content") or "")[:160],
                    "seed_query_count": len(e["seed_queries"]),
                })
            return {"turn": self._turn, "size": len(self._entries),
                    "max_score": MAX_SCORE,
                    "min_serve_score": MIN_SERVE_SCORE,
                    "entries": out}

    def serve_hits(self, entries):
        """Buffered hit dicts for a cache-served answer — fresh dict copies
        (the caller may annotate them; the buffer's own state stays clean)."""
        return [dict(e["hit"]) for e in entries]
