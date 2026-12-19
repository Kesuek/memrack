"""L0 contracts: the data shapes that cross module boundaries.

Pure value objects, no state, no I/O. The JSON shapes of the tool answers are
NOT changed here — the adapter still formats them; these contracts only carry
what the flows pass around.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Any, Iterable


@dataclass(frozen=True)
class ScopeKey:
    """Who owns this memory access: profile (tenant), client (agent), session.

    In daemon mode every call carries its ScopeKey explicitly — no process- or
    thread-global binding (the MemoryProvider multiplexing contract).
    """

    profile: str = "default"
    client: str = "hermes"
    session: str = ""

    def __post_init__(self) -> None:
        if not str(self.profile).strip():
            raise ValueError("ScopeKey.profile must not be empty")
        if not str(self.client).strip():
            raise ValueError("ScopeKey.client must not be empty")

    def as_dict(self) -> dict[str, str]:
        return {"profile": self.profile, "client": self.client, "session": self.session}


@dataclass
class SearchRequest:
    """One explicit search. ``mode='all'`` means the union of every mode the
    rack's cards carry — never a hardcoded list (the old _SEARCH_MODES law)."""

    query: str
    mode: str = "all"
    backend: str | None = None
    limit: int = 8
    scope: ScopeKey = field(default_factory=ScopeKey)

    def __post_init__(self) -> None:
        self.query = str(self.query or "").strip()
        self.limit = max(1, min(int(self.limit), 32))


def hit_key(hit: dict[str, Any]) -> str:
    """Fusion identity per target: backend + target (or backend + content)."""
    target = hit.get("target")
    if target is None or str(target).strip() == "":
        return "%s:content:%s" % (str(hit.get("backend") or ""),
                                  hit.get("content") or "")
    return "%s:%s" % (hit.get("backend"), target)


_TOKEN = re.compile(r"[\w\-]+", re.UNICODE)


def query_tokens(text: str) -> frozenset[str]:
    """Deterministic similarity vocabulary (lowercased word tokens, len > 1)."""
    return frozenset(t.lower() for t in _TOKEN.findall(text or "") if len(t) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    inter = len(a & b)
    return inter / len(a | b) if inter else 0.0


def estimate_tokens(text: str) -> int:
    """Cheap, deterministic token estimate (~4 chars per token)."""
    s = str(text or "")
    return max(1, (len(s) + 3) // 4)


def hit_tokens(hit: dict[str, Any]) -> int:
    body = hit.get("snippet") or hit.get("content") or ""
    return estimate_tokens(str(body))


def union_modes(cards: dict[str, dict[str, Any]], names: Iterable[str] | None = None) -> list[str]:
    """Capability discovery: the ordered union of search modes carried by the
    cards of the given backends (all rack cards when names is None)."""
    picked: list[str] = []
    for name in (names if names is not None else cards.keys()):
        card = cards.get(name) or {}
        for mode in card.get("modes") or ():
            if mode not in picked:
                picked.append(mode)
    return picked
