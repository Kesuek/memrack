"""recall.py — automatic working-memory recall (W1 WM).

An automatic recall turns the conversation input into a search query and
publishes fresh hits onto the pinboard:

    text + active pins + last context -> prepare_query -> staged search
    -> generation/session guard -> publish (pinboard.seed)

Laws baked in here:
- Query preparation only concatenates: user text first, then the active pins
  (bounded count / chars), then the last context; deterministic and bounded.
- The search callable is INJECTED (`search_fn(query) -> list[hits]`, plus an
  optional pre-warmed `vec_fn(query) -> list[hits]`). This module never
  imports LTM, backends or a store.
- Staged, no thread zoo: the immediate stage (fts/pointers) runs first, the
  warm vec stage only runs while the time budget (`budget_s`) is left; the
  immediate hits stay first in the result order and the `limit` cap applies
  to the combined list.
- Generation/session guard: every recall bumps the generation; when a search
  callable returns after a newer recall started (`bump()` or another
  `recall()`) or after the pinboard switched its session/client scope, the
  late result is discarded — it is never seeded onto the pinboard.
- A recall produces a bounded `Hint` (keyword list, turn, source) for the
  ops/observability surface.
"""

from __future__ import annotations

import re
import threading
import time
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from memrack_core.kernel.contracts import Hint, Pin
from .pinboard import Pinboard

__all__ = ["RecallEngine", "make_hint", "prepare_query"]

_TOKEN_RE = re.compile(r"[\w\-]+", re.UNICODE)

_DEFAULT_LIMIT = 8
_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_QUERY_CHARS = 400
_DEFAULT_MAX_QUERY_PINS = 3
_DEFAULT_PIN_QUERY_CHARS = 80
_DEFAULT_CONTEXT_QUERY_CHARS = 120
_DEFAULT_HINT_CHARS = 240
_DEFAULT_MAX_KEYWORDS = 8
_DEFAULT_KEYWORD_MIN_LEN = 2
_DEFAULT_KEYWORD_MAX_LEN = 40


def _collapse(text: Any) -> str:
    return " ".join(str(text or "").split())


def _pin_content(pin: Any) -> str:
    if isinstance(pin, Mapping):
        content = pin.get("content")
    else:
        content = getattr(pin, "content", None)
    return _collapse(content)


def prepare_query(
    text: Any,
    *,
    pins: Iterable[Any] | None = None,
    last_context: Any = "",
    max_chars: int = _DEFAULT_MAX_QUERY_CHARS,
    max_pins: int = _DEFAULT_MAX_QUERY_PINS,
    pin_chars: int = _DEFAULT_PIN_QUERY_CHARS,
    context_chars: int = _DEFAULT_CONTEXT_QUERY_CHARS,
) -> str:
    """Build the recall query: user text + active pins + last context (bounded)."""
    parts: list[str] = []
    text_part = _collapse(text)
    if text_part:
        parts.append(text_part)
    pin_count = 0
    for pin in pins or []:
        if pin_count >= max(0, int(max_pins)):
            break
        content = _pin_content(pin)
        if not content:
            continue
        parts.append(content[:max(0, int(pin_chars))])
        pin_count += 1
    context = _collapse(last_context)
    if context:
        parts.append(context[:max(0, int(context_chars))])
    query = " ".join(parts)
    cap = max(0, int(max_chars))
    if cap and len(query) > cap:
        query = query[:cap].rstrip()
    return query


def make_hint(
    text: Any,
    *,
    max_keywords: int = _DEFAULT_MAX_KEYWORDS,
    min_len: int = _DEFAULT_KEYWORD_MIN_LEN,
    max_len: int = _DEFAULT_KEYWORD_MAX_LEN,
    turn: int = 0,
    source: str = "observe",
) -> Hint:
    """Bounded hint: lowercased unique keywords in first-seen order + short text."""
    collapsed = _collapse(text)
    keywords: list[str] = []
    seen: set[str] = set()
    for raw in _TOKEN_RE.findall(collapsed):
        token = raw.lower()
        if len(token) < max(1, int(min_len)) or len(token) > max(1, int(max_len)):
            continue
        if token in seen:
            continue
        seen.add(token)
        keywords.append(token)
        if len(keywords) >= max(0, int(max_keywords)):
            break
    return Hint(
        text=collapsed[:_DEFAULT_HINT_CHARS],
        keywords=keywords,
        turn=int(turn or 0),
        source=str(source or ""),
    )


def _hit_dict(hit: Any) -> dict[str, Any]:
    if isinstance(hit, Mapping):
        return dict(hit)
    to_dict = getattr(hit, "to_dict", None)
    if callable(to_dict):
        return to_dict()
    as_dict = getattr(hit, "as_dict", None)
    if callable(as_dict):
        return as_dict()
    return {"content": str(hit)}


def _wm_section(config: Any) -> Any:
    if isinstance(config, Mapping):
        nested = config.get("wm")
        return nested if isinstance(nested, Mapping) else config
    if config is None:
        return {}
    return getattr(config, "wm", config)


def _pick(section: Any, name: str, default: Any) -> Any:
    if isinstance(section, Mapping):
        value = section.get(name, default)
    else:
        value = getattr(section, name, default)
    return default if value is None else value


class RecallEngine:
    """Automatic recall engine bound to one pinboard (thread-safe, kernel-only)."""

    def __init__(
        self,
        pinboard: Pinboard,
        config: Any = None,
        *,
        search_fn: Callable[[str], Iterable[Any]] | None = None,
        vec_fn: Callable[[str], Iterable[Any]] | None = None,
        limit: int | None = None,
        budget_s: float | None = None,
        max_query_chars: int = _DEFAULT_MAX_QUERY_CHARS,
    ) -> None:
        section = _wm_section(config)
        self._lock = threading.RLock()
        self._pinboard = pinboard
        self._search_fn = search_fn
        self._vec_fn = vec_fn
        self._generation = 0
        self._limit = int(limit if limit is not None
                          else _pick(section, "recall_limit", _DEFAULT_LIMIT))
        self._budget_s = float(budget_s if budget_s is not None
                               else _pick(section, "recall_budget_s", _DEFAULT_BUDGET_S))
        self._max_query_chars = int(max_query_chars)
        self._hint_max_keywords = int(
            _pick(section, "hint_max_keywords", _DEFAULT_MAX_KEYWORDS)
        )
        self._hint_keyword_min_len = int(
            _pick(section, "hint_keyword_min_len", _DEFAULT_KEYWORD_MIN_LEN)
        )
        self._hint_keyword_max_len = int(
            _pick(section, "hint_keyword_max_len", _DEFAULT_KEYWORD_MAX_LEN)
        )

    # ── state ──

    @property
    def generation(self) -> int:
        with self._lock:
            return self._generation

    @property
    def pinboard(self) -> Pinboard:
        return self._pinboard

    @property
    def limit(self) -> int:
        return self._limit

    @property
    def budget_s(self) -> float:
        return self._budget_s

    def bump(self) -> int:
        """Invalidate every in-flight recall (session switch, reset)."""
        with self._lock:
            self._generation += 1
            return self._generation

    def make_hint(self, text: Any, *, turn: int | None = None, source: str = "recall") -> Hint:
        return make_hint(
            text,
            max_keywords=self._hint_max_keywords,
            min_len=self._hint_keyword_min_len,
            max_len=self._hint_keyword_max_len,
            turn=self._pinboard.turn if turn is None else turn,
            source=source,
        )

    # ── recall ──

    def _scope_key(self) -> tuple[str, str] | None:
        scope = self._pinboard.scope
        return None if scope is None else (scope.client, scope.session)

    def recall(
        self,
        text: Any = "",
        *,
        pins: Iterable[Any] | None = None,
        last_context: Any = "",
        search_fn: Callable[[str], Iterable[Any]] | None = None,
        vec_fn: Callable[[str], Iterable[Any]] | None = None,
        limit: int | None = None,
    ) -> dict[str, Any]:
        """Run one automatic recall; returns the wire-ish result dict."""
        with self._lock:
            self._generation += 1
            generation = self._generation
            session = self._scope_key()
        active_pins = list(pins) if pins is not None else self._pinboard.snapshot()
        text_part = "" if text is None else str(text)
        query = prepare_query(
            text_part,
            pins=active_pins,
            last_context=last_context,
            max_chars=self._max_query_chars,
        )
        hint = self.make_hint(text_part or query, source="recall")
        search = search_fn if search_fn is not None else self._search_fn
        warm = vec_fn if vec_fn is not None else self._vec_fn
        started = time.monotonic()
        deadline = started + max(0.0, self._budget_s)
        stages: list[str] = []
        hits: list[Any] = []
        if search is not None and query:
            stages.append("immediate")
            hits.extend(list(search(query) or []))
        if warm is not None and query and self._budget_s > 0 and time.monotonic() < deadline:
            stages.append("vec")
            hits.extend(list(warm(query) or []))
        cap = self._limit if limit is None else int(limit)
        if cap >= 0:
            hits = hits[:cap]
        with self._lock:
            stale = (
                self._generation != generation
                or self._scope_key() != session
            )
            if stale:
                return {
                    "stale": True,
                    "generation": generation,
                    "current_generation": self._generation,
                    "query": query,
                    "hint": hint.as_dict(),
                    "hits": [],
                    "published": {
                        "added": 0,
                        "refreshed": 0,
                        "size": self._pinboard.size,
                    },
                    "pins": [pin.as_dict() for pin in self._pinboard.snapshot()],
                    "stages": stages,
                }
        if hits:
            published = self._pinboard.seed(hits, query=query)
        else:
            published = {"added": 0, "refreshed": 0, "size": self._pinboard.size}
        return {
            "stale": False,
            "generation": generation,
            "current_generation": generation,
            "query": query,
            "hint": hint.as_dict(),
            "hits": [_hit_dict(hit) for hit in hits],
            "published": published,
            "pins": [pin.as_dict() for pin in self._pinboard.snapshot()],
            "stages": stages,
        }
