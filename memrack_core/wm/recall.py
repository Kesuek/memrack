"""WM automatic recall — keyword hints and the tiered recall flow.

Three recall channels, all filling the same pinboard:

  * **user hashtags** (:func:`parse_user_hashtags`) — the user types
    ``#Polizeigewerkschaft`` (or ``#"Manuel Ostermann"``) in their message.
    Parsed over the whole user text, code blocks/numeric/hex ignored; runs
    reaktive in the CURRENT turn (:func:`reactive_recall`).
  * **assistant text hint** (:func:`parse_text_hint`) — the assistant ends a
    message with an explicit line ``RECALL: #ostermann #arztbesuch``
    (only a line starting with the RECALL: prefix counts; a stray hashtag in
    prose never does). Next-turn hint.
  * **assistant tool hint** (:func:`parse_tool_hint`) — the assistant calls
    ``memrack_recall_terms(keywords=[...])`` (schema: :func:`recall_tool_schema`).
    Next-turn hint.

A hint is read at the end of the turn (sync_turn) / at turn start for user
hashtags, the recall runs asynchronously, and selection reads the pinboard.
A stale generation is discarded (:func:`automatic_recall` takes ``is_current``).
The recall path never touches heat (search binding defaults to touch=False).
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
_FENCE = re.compile(r"```.*?```", re.S)
_HEX6 = re.compile(r"[0-9a-fA-F]{6}")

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
    """Hashtags of the LAST line that STARTS WITH ``RECALL:`` — only that
    explicit prefix counts (a stray hashtag, ticket number or hex colour in
    prose never becomes a hint)."""
    text = _FENCE.sub(" ", str(assistant_text or ""))
    for line in reversed(text.splitlines()):
        s = line.strip()
        if not s.startswith(HINT_PREFIX):
            continue
        found = clean_keywords(_HASHTAG.findall(s[len(HINT_PREFIX):]))
        if found:
            return found
    return ()



def parse_user_hashtags(text: str | None, *, prefix: str = "#",
                        ignore_code_blocks: bool = True,
                        ignore_numeric: bool = True,
                        ignore_hex_colors: bool = True) -> tuple[str, ...]:
    """User-authored search hints: ``#word`` or ``#"multi word"`` anywhere in
    the user message (all lines). Fenced code blocks, pure numbers (#123),
    hex colours (#ff00aa) and markdown headings (# word) are ignored."""
    raw = str(text or "")
    if ignore_code_blocks:
        raw = _FENCE.sub(" ", raw)
    if not raw or not prefix:
        return ()
    out: list[str] = []
    i, n = 0, len(raw)
    while i < n:
        if raw[i] != prefix:
            i += 1
            continue
        j = i + 1
        if j < n and raw[j] == '"':
            end = raw.find('"', j + 1)
            if end == -1:
                i = j
                continue
            word = raw[j + 1:end]
            i = end + 1
        else:
            k = j
            while k < n and not raw[k].isspace() and raw[k] != prefix:
                k += 1
            word = raw[j:k]
            i = k
        word = word.strip().strip(".,;:!?()[]{}\"'")
        if not word:
            continue
        if ignore_numeric and word.isdigit():
            continue
        if ignore_hex_colors and _HEX6.fullmatch(word):
            continue
        out.append(word)
    return clean_keywords(out)


def user_hint(user_text: str | None, *, turn: int = 0, session: str = "",
              **kwargs: Any) -> RecallHint | None:
    """The user channel as a RecallHint (None when the message has no hashtags)."""
    kws = parse_user_hashtags(user_text, **kwargs)
    if not kws:
        return None
    return RecallHint(kws, source="user", turn=turn, session=session)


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

    def put(self, scope: ScopeKey, hint: RecallHint) -> bool:
        """Store a hint. A stale hint (older turn than the stored one) is
        rejected — ``False`` — so a late arrival never overwrites a newer hint."""
        if not hint.keywords:
            return False
        key = self._key(scope)
        with self._lock:
            cur = self._hints.get(key)
            if cur is not None and hint.turn < cur.turn:
                return False
            self._hints[key] = hint
            return True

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


def ltm_search_binding(backends: dict[str, Any], cards: dict[str, dict[str, Any]],
                       *, touch: bool = False) -> Callable[..., dict[str, Any]]:
    """Adapter-style search binding over the LTM search flow.

    The recall path NEVER touches heat (``touch=False`` is the default here):
    automatic recalls must not inflate the facts' hit counters — a self-
    reinforcing loop nobody asked for.
    """
    from ..contracts import SearchRequest
    from ..ltm.search_flow import explicit_search

    def search(query: str, mode: str, limit: int, *, budget_s: float = 2.0) -> dict[str, Any]:
        return explicit_search(backends, cards,
                               SearchRequest(query=query, mode=mode, limit=limit),
                               budget_s=budget_s, touch=touch)
    return search


def automatic_recall(hint: RecallHint, pinboard: Pinboard, *,
                     search: Callable[..., dict[str, Any]],
                     limit: int = 5,
                     tier: str = "all",
                     fast_modes: tuple[str, ...] = ("fts", "pointers"),
                     slow_modes: tuple[str, ...] = ("vec",),
                     fast_budget_s: float = 0.2,
                     slow_budget_s: float = 10.0,
                     is_current: Callable[[], bool] | None = None) -> RecallOutcome:
    """Run the tiered recall for one hint and seed the pinboard.

    ``search(query, mode, limit, *, budget_s)`` is the caller's LTM search
    binding (see :func:`ltm_search_binding` — it wraps ``explicit_search`` with
    the rack + cards and keeps ``touch=False``). The flow never touches
    backends directly. ``tier``: "fast" (fts/pointers, default budget 0.2 s),
    "slow" (vec, budget 10 s — the CPU query embed takes ~2.8 s) or "all".
    A result arriving when ``is_current()`` is false (session switch,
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
        budget = slow_budget_s if mode in slow_modes else fast_budget_s
        try:
            answer = search(query, mode, limit, budget_s=budget) or {}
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


def reactive_recall(user_text: str | None, pinboard: Pinboard, *,
                    search: Callable[..., dict[str, Any]],
                    limit: int = 5,
                    tier: str = "all",
                    fast_modes: tuple[str, ...] = ("fts", "pointers"),
                    slow_modes: tuple[str, ...] = ("vec",),
                    fast_budget_s: float = 0.2,
                    slow_budget_s: float = 10.0,
                    is_current: Callable[[], bool] | None = None,
                    turn: int = 0, session: str = "",
                    **user_hint_kwargs: Any) -> RecallOutcome:
    """The reactive channel: user hashtags in the CURRENT message trigger an
    immediate recall on the same pinboard (before the model answers)."""
    hint = user_hint(user_text, turn=turn, session=session, **user_hint_kwargs)
    if hint is None:
        return RecallOutcome(skipped="no user hashtags")
    return automatic_recall(hint, pinboard, search=search, limit=limit, tier=tier,
                            fast_modes=fast_modes, slow_modes=slow_modes,
                            fast_budget_s=fast_budget_s, slow_budget_s=slow_budget_s,
                            is_current=is_current)
