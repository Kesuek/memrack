"""WM automatic recall — keyword hints and the tiered recall flow.

The model supplies the search terms for the NEXT turn. Two channels are
supported side by side (the user picks; both may be enabled):

  * **text hint** — the assistant ends a message with a hashtag line::

        RECALL: #ostermann #arztbesuch

    Parsed from the LAST line that carries a hashtag (strict: bounded count
    and length, never a scan of the whole message).
  * **tool hint** — the assistant calls ``memrack_recall_terms(keywords=[...])``
    (schema: :func:`recall_tool_schema`).

The hint is a NEXT-turn hint: it is read at the end of the turn (sync_turn),
the recall runs asynchronously, and next turn's selection reads the pinboard.
A stale generation is discarded (:func:`automatic_recall` takes ``is_current``).
"""

from __future__ import annotations

import re
import threading
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable

from ..contracts import ScopeKey
from .pinboard import Pinboard

MAX_KEYWORDS = 8
MIN_KEYWORD_LEN = 2
MAX_KEYWORD_LEN = 40
HINT_PREFIX = "RECALL:"

_HASHTAG = re.compile(r"#[^\s#]+")
_SPLIT = re.compile(r"[\s,;]+")

#: Static system-prompt addition (stable text — safe for the prompt cache).
HINT_INSTRUCTION = (
    "To help memrack preload relevant memories for the next user message, you may "
    "end your reply with one line: RECALL: #keyword #another  — 2 to 6 short "
    "hashtags naming people, topics or open points worth remembering."
)

TOOL_NAME = "memrack_recall_terms"


# ── keyword cleaning & parsing ──────────────────────────────────────────────

def clean_keywords(raw: Iterable[Any]) -> tuple[str, ...]:
    """Deterministic keyword list: strip #, trim punctuation, dedupe (lowercase),
    drop anything shorter than 2 or longer than 40 chars, cap at 8."""
    out: list[str] = []
    seen: set[str] = set()
    for item in raw or ():
        word = str(item or "").strip().lstrip("#").strip()
        word = word.strip(".,;:!?\"'()[]{}")
        if len(word) < MIN_KEYWORD_LEN or len(word) > MAX_KEYWORD_LEN:
            continue
        low = word.lower()
        if low in seen:
            continue
        seen.add(low)
        out.append(word)
        if len(out) >= MAX_KEYWORDS:
            break
    return tuple(out)


def parse_text_hint(assistant_text: str | None) -> tuple[str, ...]:
    """Hashtags of the LAST line that carries one (the RECALL line). Empty if none."""
    for line in reversed(str(assistant_text or "").splitlines()):
        if "#" not in line:
            continue
        found = clean_keywords(_HASHTAG.findall(line))
        if found:
            return found
    return ()


def parse_tool_hint(args: Any) -> tuple[str, ...]:
    """Keywords from a ``memrack_recall_terms`` call (list or whitespace string)."""
    if not isinstance(args, dict):
        return ()
    raw = args.get("keywords")
    if raw is None:
        return ()
    if isinstance(raw, str):
        raw = _SPLIT.split(raw)
    if not isinstance(raw, (list, tuple)):
        return ()
    return clean_keywords(raw)


def render_hint(keywords: Iterable[Any]) -> str:
    """The text form the model is asked to emit: ``RECALL: #a #b``."""
    kws = clean_keywords(keywords)
    if not kws:
        return ""
    return HINT_PREFIX + " " + " ".join("#" + k for k in kws)


def recall_tool_schema() -> dict[str, Any]:
    """OpenAI function-calling schema for the tool channel."""
    return {
        "name": TOOL_NAME,
        "description": (
            "Provide 2-6 keywords (people, topics, open points) so memrack can "
            "preload relevant memories for the next turn. This is a hint, not a search; "
            "it returns immediately."
        ),
        "parameters": {
            "type": "object",
            "properties": {
                "keywords": {
                    "type": "array",
                    "items": {"type": "string"},
                    "description": "2-6 short keywords (no # prefix needed).",
                },
            },
            "required": ["keywords"],
        },
    }


# ── choosing the channel (the user picks via config) ────────────────────────

HINT_MODES = ("off", "text", "tool", "both")


def _tool_call_parts(call: Any) -> tuple[str, Any]:
    if isinstance(call, dict):
        fn = call.get("function")
        if isinstance(fn, dict):
            return str(fn.get("name") or ""), fn.get("arguments")
        return str(call.get("name") or ""), call.get("arguments", call.get("args"))
    return "", None


def hint_from_turn(mode: str, assistant_text: str | None = None,
                   tool_calls: Iterable[Any] | None = None, *,
                   turn: int = 0, session: str = "") -> RecallHint | None:
    """Pick the hint for one turn according to the configured mode.

    mode: "off" (never) | "text" (hashtag RECALL line) | "tool"
    (memrack_recall_terms call) | "both". In "both" a tool hint wins over the
    text hint (structured and explicit); the text hint is the fallback.
    ``tool_calls`` items may be ``{"name", "arguments"}`` or the OpenAI shape
    ``{"function": {"name", "arguments"}}`` (arguments may be a JSON string).
    """
    if mode not in HINT_MODES or mode == "off":
        return None
    import json as _json

    def _tool_keywords() -> tuple[str, ...]:
        for call in tool_calls or ():
            name, args = _tool_call_parts(call)
            if name != TOOL_NAME:
                continue
            if isinstance(args, str):
                try:
                    args = _json.loads(args)
                except Exception:  # noqa: BLE001 — malformed tool args = no hint
                    continue
            found = parse_tool_hint(args)
            if found:
                return found
        return ()

    if mode in ("tool", "both"):
        kws = _tool_keywords()
        if kws:
            return RecallHint(kws, source="tool", turn=turn, session=session)
    if mode in ("text", "both"):
        kws = parse_text_hint(assistant_text)
        if kws:
            return RecallHint(kws, source="text", turn=turn, session=session)
    return None


# ── hint storage ────────────────────────────────────────────────────────────

@dataclass(frozen=True)
class RecallHint:
    """One hint waiting for the next turn. ``source`` is "text" or "tool"."""

    keywords: tuple[str, ...]
    source: str = "text"
    turn: int = 0
    session: str = ""

    def as_query(self) -> str:
        return " ".join(self.keywords)

    def as_dict(self) -> dict[str, Any]:
        return {"keywords": list(self.keywords), "source": self.source,
                "turn": self.turn, "session": self.session}


class HintStore:
    """Latest hint per scope, consumed one-shot by the recall (thread-safe)."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._hints: dict[tuple[str, str, str], RecallHint] = {}

    @staticmethod
    def _key(scope: ScopeKey) -> tuple[str, str, str]:
        return (scope.profile, scope.client, scope.session)

    def put(self, scope: ScopeKey, hint: RecallHint) -> None:
        if not hint.keywords:
            return
        with self._lock:
            self._hints[self._key(scope)] = hint

    def consume(self, scope: ScopeKey) -> RecallHint | None:
        with self._lock:
            return self._hints.pop(self._key(scope), None)

    def peek(self, scope: ScopeKey) -> RecallHint | None:
        with self._lock:
            return self._hints.get(self._key(scope))

    def clear(self, scope: ScopeKey) -> None:
        with self._lock:
            self._hints.pop(self._key(scope), None)


# ── the flow ────────────────────────────────────────────────────────────────

@dataclass
class RecallOutcome:
    """What one automatic_recall call did (honest, no silent zero)."""

    published: int = 0
    refreshed: int = 0
    queries: list[str] = field(default_factory=list)
    modes: list[str] = field(default_factory=list)
    errors: list[str] = field(default_factory=list)
    skipped: str = ""

    def as_dict(self) -> dict[str, Any]:
        return {"published": self.published, "refreshed": self.refreshed,
                "queries": list(self.queries), "modes": list(self.modes),
                "errors": list(self.errors), "skipped": self.skipped}


def automatic_recall(hint: RecallHint, pinboard: Pinboard, *,
                     search: Callable[[str, str, int], dict[str, Any]],
                     limit: int = 5,
                     tier: str = "all",
                     fast_modes: tuple[str, ...] = ("fts", "pointers"),
                     slow_modes: tuple[str, ...] = ("vec",),
                     is_current: Callable[[], bool] | None = None) -> RecallOutcome:
    """Run the tiered recall for one hint and seed the pinboard.

    ``search(query, mode, limit)`` is the caller's LTM search binding (the
    adapter wraps ``explicit_search`` with its rack + cards). The flow never
    touches backends directly. ``tier``: "fast" (fts/pointers), "slow" (vec)
    or "all". A result arriving when ``is_current()`` is false (session switch,
    superseded generation) is discarded, not seeded.
    """
    outcome = RecallOutcome()
    if not hint.keywords:
        outcome.skipped = "no keywords"
        return outcome
    if tier not in ("fast", "slow", "all"):
        outcome.skipped = "unknown tier %r" % (tier,)
        return outcome

    modes: list[str] = []
    if tier in ("fast", "all"):
        modes.extend(fast_modes)
    if tier in ("slow", "all"):
        modes.extend(slow_modes)

    query = hint.as_query()
    outcome.queries.append(query)

    for mode in modes:
        if is_current is not None and not is_current():
            outcome.skipped = "stale"
            return outcome
        try:
            answer = search(query, mode, limit) or {}
        except Exception as exc:  # noqa: BLE001 — one mode never breaks the recall
            outcome.errors.append("%s: %s" % (mode, exc))
            continue
        hits = list(answer.get("results") or [])
        scope_info = answer.get("cache_scope") or {}
        cov = set(scope_info.get("modes") or [mode])
        rack_wide = bool(scope_info.get("rack_wide"))
        if is_current is not None and not is_current():
            outcome.skipped = "stale"
            return outcome
        if hits:
            res = pinboard.seed(hits, query, coverage=frozenset(cov),
                                rack_wide=rack_wide, limit=limit)
            outcome.published += int(res.get("added") or 0)
            outcome.refreshed += int(res.get("refreshed") or 0)
        outcome.modes.append(mode)
        for err in answer.get("engine_errors") or []:
            outcome.errors.append("%s: %s" % (mode, err))
    return outcome
