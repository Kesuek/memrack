"""contracts.py — pure value objects and helpers for the L0 kernel (no I/O, no state)."""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timezone
from typing import Any, Iterable, Mapping, Sequence

MODE_ALL: str = "all"
MIN_LIMIT: int = 1
MAX_LIMIT: int = 32
DEFAULT_LIMIT: int = 8
WRITE_KINDS: tuple[str, ...] = ("explicit", "curated")
EPISODIC: str = "episodic"
INGEST_STATES: tuple[str, ...] = ("queued", "running", "done", "failed")

_MODE_RE = re.compile(r"^[a-z][a-z0-9_-]{0,31}$")
_NAME_RE = re.compile(r"^[a-z0-9][a-z0-9_-]{0,63}$")
_TS_RE = re.compile(r"^\d{4}-\d{2}-\d{2}T\d{2}:\d{2}:\d{2}\.\d{6}Z$")

HIT_FIELDS: tuple[str, ...] = (
    "backend",
    "kind",
    "id",
    "content",
    "target",
    "snippet",
    "chunk_id",
    "source_ref",
    "ref",
    "rank",
    "distance",
    "ts",
    "hits",
    "score",
    "found_by",
    "mode",
    "cached",
)

CARD_FIELDS: tuple[str, ...] = (
    "name",
    "best_for",
    "limits",
    "modes",
    "write",
    "search",
    "built_in",
    "origin",
    "declared",
    "env_gap",
    "draft",
    "pending_confirmation",
    "pending_hint",
    "mirrored_tools",
    "forward_turns",
    "forward_transcript",
    "get",
    "pages",
    "ingest",
)

ANSWER_FIELDS: tuple[str, ...] = (
    "query",
    "mode",
    "backend",
    "ms",
    "results",
    "engine_errors",
    "cached",
    "cache_scope",
    "buffer",
    "hint",
    "vec_backlog",
    "rack_status",
    "cards",
    "error",
    "error_kind",
)

INGEST_JOB_FIELDS: tuple[str, ...] = (
    "id",
    "source_ref",
    "state",
    "chunks_total",
    "chunks_done",
    "error",
    "path",
    "text",
    "chunk_chars",
    "chunk_overlap",
    "created_at",
    "updated_at",
)

SCOPE_FIELDS: tuple[str, ...] = ("profile", "client", "session", "agent")


class ContractError(ValueError):
    """Ein Contract-Wert verletzt das Gesetz (fail-closed, nie stilles Defaulting)."""


def _has_control_chars(text: str) -> bool:
    """True for C0, DEL and C1 control characters (checked before any strip)."""
    return any(ord(ch) < 0x20 or 0x7F <= ord(ch) <= 0x9F for ch in text)


@dataclass(frozen=True)
class ScopeKey:
    profile: str = "default"
    client: str = "hermes"
    session: str = ""
    agent: str = ""

    def __post_init__(self) -> None:
        raw_profile = self.profile if isinstance(self.profile, str) else ""
        if _has_control_chars(raw_profile):
            raise ContractError(f"invalid scope profile {self.profile!r}")
        profile = raw_profile.strip()
        if not profile or not _NAME_RE.fullmatch(profile):
            raise ContractError(f"invalid scope profile {self.profile!r}")
        raw_client = self.client if isinstance(self.client, str) else ""
        if _has_control_chars(raw_client):
            raise ContractError(f"invalid scope client {self.client!r}")
        client = raw_client.strip()
        if not client or not _NAME_RE.fullmatch(client):
            raise ContractError(f"invalid scope client {self.client!r}")
        if not isinstance(self.session, str):
            raise ContractError(f"invalid scope session {self.session!r}")
        if _has_control_chars(self.session):
            raise ContractError(f"invalid scope session {self.session!r}")
        session = self.session.strip()
        if len(session) > 128:
            raise ContractError(f"invalid scope session {self.session!r}")
        if not isinstance(self.agent, str):
            raise ContractError(f"invalid scope agent {self.agent!r}")
        if _has_control_chars(self.agent):
            raise ContractError(f"invalid scope agent {self.agent!r}")
        agent = self.agent.strip()
        if agent and not _NAME_RE.fullmatch(agent):
            raise ContractError(f"invalid scope agent {self.agent!r}")
        object.__setattr__(self, "profile", profile)
        object.__setattr__(self, "client", client)
        object.__setattr__(self, "session", session)
        object.__setattr__(self, "agent", agent)

    def key(self) -> str:
        return f"{self.profile}|{self.client}|{self.session}|{self.agent}"

    def as_dict(self) -> dict[str, str]:
        return {
            "profile": self.profile,
            "client": self.client,
            "session": self.session,
            "agent": self.agent,
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "ScopeKey":
        # Only missing fields fall back to defaults; explicit values go through validation.
        return cls(
            profile=data["profile"] if "profile" in data else "default",
            client=data["client"] if "client" in data else "hermes",
            session=data["session"] if "session" in data else "",
            agent=data["agent"] if "agent" in data else "",
        )


@dataclass(frozen=True)
class SearchRequest:
    query: str
    mode: str = MODE_ALL
    backend: str | None = None
    limit: int = DEFAULT_LIMIT
    scope: ScopeKey = field(default_factory=ScopeKey)

    def __post_init__(self) -> None:
        query = str(self.query or "").strip()
        if not isinstance(self.mode, str) or not _MODE_RE.fullmatch(self.mode):
            raise ContractError(f"invalid search mode {self.mode!r}")
        backend = self.backend
        if backend is not None:
            if not isinstance(backend, str):
                raise ContractError(f"invalid backend {backend!r}")
            backend = backend.strip()
            if not backend or not _NAME_RE.fullmatch(backend):
                raise ContractError(f"invalid backend {self.backend!r}")
        try:
            limit = int(self.limit)
        except (TypeError, ValueError, OverflowError):
            raise ContractError(f"invalid search limit {self.limit!r}") from None
        limit = max(MIN_LIMIT, min(MAX_LIMIT, limit))
        scope = self.scope
        if not isinstance(scope, ScopeKey):
            if isinstance(scope, Mapping):
                scope = ScopeKey.from_dict(scope)
            else:
                raise ContractError(f"invalid search scope {scope!r}")
        object.__setattr__(self, "query", query)
        object.__setattr__(self, "backend", backend)
        object.__setattr__(self, "limit", limit)
        object.__setattr__(self, "scope", scope)

    def cache_scope(
        self,
        *,
        backends: Sequence[str],
        modes: Sequence[str],
        rack_wide: bool,
    ) -> dict[str, Any]:
        normalized = " ".join(sorted(t for t in (self.query or "").lower().split() if t))
        return {
            "query": normalized,
            "modes": sorted({str(mode) for mode in modes}),
            "backends": sorted({str(backend) for backend in backends}),
            "limit": self.limit,
            "rack_wide": bool(rack_wide),
        }

    def as_dict(self) -> dict[str, Any]:
        return {
            "query": self.query,
            "mode": self.mode,
            "backend": self.backend,
            "limit": self.limit,
            "scope": self.scope.as_dict(),
        }

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchRequest":
        # Only missing fields default; explicit values (including invalid ones) hit validation.
        kwargs: dict[str, Any] = {
            "query": data["query"] if "query" in data else "",
        }
        for key in ("mode", "backend", "limit", "scope"):
            if key in data:
                kwargs[key] = data[key]
        return cls(**kwargs)


@dataclass
class Hit:
    backend: str
    kind: str = ""
    id: int | str | None = None
    content: str | None = None
    target: str | None = None
    snippet: str | None = None
    chunk_id: int | None = None
    source_ref: str | None = None
    ref: str | None = None
    rank: int | None = None
    distance: float | None = None
    ts: str | None = None
    hits: int = 0
    score: float = 0.0
    found_by: list[str] = field(default_factory=list)
    mode: str | None = None
    cached: bool | None = None

    def key(self) -> str:
        return hit_key(self)

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in HIT_FIELDS:
            value = getattr(self, name)
            if name == "found_by":
                value = list(value or [])
            out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Hit":
        payload = {name: data[name] for name in HIT_FIELDS if name in data}
        if payload.get("found_by") is None and "found_by" in payload:
            payload["found_by"] = []
        return cls(**payload)


@dataclass
class Card:
    name: str
    best_for: str = ""
    limits: str = ""
    modes: list[str] = field(default_factory=list)
    write: bool = False
    search: bool = False
    built_in: bool = False
    origin: str = "code"
    declared: list[str] = field(default_factory=list)
    env_gap: str | None = None
    draft: bool | None = None
    pending_confirmation: bool | None = None
    pending_hint: str | None = None
    mirrored_tools: dict[str, str] | None = None
    forward_turns: bool | None = None
    forward_transcript: bool | None = None
    get: bool = False
    pages: bool = False
    ingest: bool = False

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in CARD_FIELDS:
            value = getattr(self, name)
            if name in ("modes", "declared"):
                value = list(value or [])
            elif name == "mirrored_tools" and isinstance(value, dict):
                value = dict(value)
            out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Card":
        payload = {name: data[name] for name in CARD_FIELDS if name in data}
        for name in ("modes", "declared"):
            if name in payload and payload[name] is None:
                payload[name] = []
        return cls(**payload)

    @classmethod
    def capability_union(
        cls,
        cards: Mapping[str, "Card | Mapping[str, Any]"],
        names: Iterable[str] | None = None,
    ) -> list[str]:
        return union_modes(cards, names)


@dataclass
class SearchAnswer:
    query: str = ""
    mode: str = MODE_ALL
    backend: str | None = None
    ms: int = 0
    results: list[Hit] = field(default_factory=list)
    engine_errors: list[dict[str, str]] = field(default_factory=list)
    cached: bool = False
    cache_scope: dict[str, Any] | None = None
    buffer: dict[str, Any] | None = None
    hint: str | None = None
    vec_backlog: int = 0
    rack_status: dict[str, Any] = field(default_factory=dict)
    cards: dict[str, Any] | None = None
    error: str | None = None
    error_kind: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in ANSWER_FIELDS:
            value = getattr(self, name)
            if name == "results":
                value = [
                    hit.to_dict()
                    if isinstance(hit, Hit)
                    else (dict(hit) if isinstance(hit, Mapping) else hit)
                    for hit in (value or [])
                ]
            elif name == "engine_errors":
                value = [
                    dict(item) if isinstance(item, Mapping) else item
                    for item in (value or [])
                ]
            out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SearchAnswer":
        payload = {name: data[name] for name in ANSWER_FIELDS if name in data}
        results = payload.get("results")
        if isinstance(results, list):
            payload["results"] = [
                Hit.from_dict(item) if isinstance(item, Mapping) else item for item in results
            ]
        if "engine_errors" in payload and payload["engine_errors"] is None:
            payload["engine_errors"] = []
        if "rack_status" in payload and payload["rack_status"] is None:
            payload["rack_status"] = {}
        return cls(**payload)


@dataclass
class IngestJob:
    id: int | None = None
    source_ref: str = ""
    state: str = "queued"
    chunks_total: int = 0
    chunks_done: int = 0
    error: str | None = None
    path: str | None = None
    text: str | None = None
    chunk_chars: int = 1200
    chunk_overlap: int = 0
    created_at: str = ""
    updated_at: str = ""

    def __post_init__(self) -> None:
        if self.state not in INGEST_STATES:
            raise ContractError(f"invalid ingest state {self.state!r}")
        if self.chunks_done < 0:
            raise ContractError(f"invalid chunks_done {self.chunks_done!r}")
        if self.chunks_total > 0 and self.chunks_done > self.chunks_total:
            raise ContractError(
                f"chunks_done {self.chunks_done!r} exceeds chunks_total {self.chunks_total!r}"
            )

    @property
    def terminal(self) -> bool:
        return self.state in ("done", "failed")

    def progress(self) -> float:
        if not self.chunks_total:
            return 0.0
        return self.chunks_done / self.chunks_total

    def to_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in INGEST_JOB_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "IngestJob":
        payload = {name: data[name] for name in INGEST_JOB_FIELDS if name in data}
        return cls(**payload)


def utc_now_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%S.%fZ")


def valid_ts(value: Any) -> bool:
    return isinstance(value, str) and _TS_RE.fullmatch(value) is not None


def hit_key(hit: "Hit | Mapping[str, Any]") -> str:
    if isinstance(hit, Mapping):
        backend = str(hit.get("backend") or "")
        target = hit.get("target")
        content = hit.get("content")
    else:
        backend = str(getattr(hit, "backend", "") or "")
        target = getattr(hit, "target", None)
        content = getattr(hit, "content", None)
    if target:
        return f"{backend}:{target}"
    return f"{backend}:content:{content or ''}"


def query_tokens(text: str) -> frozenset[str]:
    tokens = re.findall(r"[\w\-]+", text or "", re.UNICODE)
    return frozenset(tok.lower() for tok in tokens if len(tok) > 1)


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 0.0
    union = a | b
    if not union:
        return 0.0
    return len(a & b) / len(union)


def estimate_tokens(text: str) -> int:
    return max(1, (len(text or "") + 3) // 4)


def hit_tokens(hit: "Hit | Mapping[str, Any]") -> int:
    if isinstance(hit, Mapping):
        snippet = hit.get("snippet")
        content = hit.get("content")
    else:
        snippet = getattr(hit, "snippet", None)
        content = getattr(hit, "content", None)
    return estimate_tokens(snippet or content or "")


def union_modes(
    cards: Mapping[str, "Card | Mapping[str, Any]"],
    names: Iterable[str] | None = None,
) -> list[str]:
    order = sorted(names) if names is not None else sorted(cards)
    seen: dict[str, None] = {}
    for name in order:
        card = cards.get(name)
        if card is None:
            continue
        if isinstance(card, Mapping):
            modes = card.get("modes") or []
        else:
            modes = getattr(card, "modes", None) or []
        for mode in modes:
            if mode not in seen:
                seen[mode] = None
    return list(seen)


# --- WM forms: Pin, Hint, SelectionPolicy, SelectionResult ------------------

PIN_FIELDS: tuple[str, ...] = (
    "ref",
    "backend",
    "content",
    "source",
    "activation",
    "relevance",
    "turn",
    "tokens",
)

HINT_FIELDS: tuple[str, ...] = ("text", "keywords", "turn", "source")

SELECTION_POLICY_FIELDS: tuple[str, ...] = (
    "budget_tokens",
    "max_items",
    "enter_score",
    "keep_score",
    "hysteresis",
    "max_snippet_chars",
)

SELECTION_RESULT_FIELDS: tuple[str, ...] = (
    "selected",
    "dropped",
    "tail_block",
    "tokens",
    "budget_tokens",
    "hysteresis_skips",
    "deduped",
)

WM_ENTER_SCORE: int = 4
WM_KEEP_SCORE: int = 1


@dataclass
class Pin:
    """One working-memory pinboard entry (derived, never persisted)."""

    ref: str = ""
    backend: str = ""
    content: str = ""
    source: str = ""
    activation: int = 0
    relevance: float = 0.0
    turn: int = 0
    tokens: int = 0

    def key(self) -> str:
        return pin_key(self)

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in PIN_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Pin":
        payload = {name: data[name] for name in PIN_FIELDS if name in data}
        return cls(**payload)


@dataclass
class Hint:
    """Working-memory recall hint: bounded keywords extracted from observed text."""

    text: str = ""
    keywords: list[str] = field(default_factory=list)
    turn: int = 0
    source: str = ""

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in HINT_FIELDS:
            value = getattr(self, name)
            if name == "keywords":
                value = list(value or [])
            out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "Hint":
        payload = {name: data[name] for name in HINT_FIELDS if name in data}
        if "keywords" in payload and payload["keywords"] is None:
            payload["keywords"] = []
        return cls(**payload)


@dataclass(frozen=True)
class SelectionPolicy:
    """Thresholds and budget of the WM context selection (hysteresis default 4/1)."""

    budget_tokens: int = 300
    max_items: int = 8
    enter_score: int = WM_ENTER_SCORE
    keep_score: int = WM_KEEP_SCORE
    hysteresis: bool = True
    max_snippet_chars: int = 240

    def as_dict(self) -> dict[str, Any]:
        return {name: getattr(self, name) for name in SELECTION_POLICY_FIELDS}

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelectionPolicy":
        payload = {name: data[name] for name in SELECTION_POLICY_FIELDS if name in data}
        return cls(**payload)

    @classmethod
    def from_config(cls, config: Any) -> "SelectionPolicy":
        """Read the wm config section (WmConfig, Config, mapping or None) with defaults."""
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

        return cls(
            budget_tokens=int(pick("budget_tokens", cls.budget_tokens)),
            max_items=int(pick("max_items", cls.max_items)),
            enter_score=int(pick("enter_score", cls.enter_score)),
            keep_score=int(pick("keep_score", cls.keep_score)),
            hysteresis=bool(pick("hysteresis", cls.hysteresis)),
            max_snippet_chars=int(pick("max_snippet_chars", cls.max_snippet_chars)),
        )


@dataclass
class SelectionResult:
    """Outcome of WM context selection: kept pins, dropped pins with reasons, tail block."""

    selected: list[Pin] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    tail_block: str = ""
    tokens: int = 0
    budget_tokens: int = 0
    hysteresis_skips: int = 0
    deduped: int = 0

    def as_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for name in SELECTION_RESULT_FIELDS:
            value = getattr(self, name)
            if name == "selected":
                value = [
                    pin.as_dict() if isinstance(pin, Pin)
                    else (dict(pin) if isinstance(pin, Mapping) else pin)
                    for pin in (value or [])
                ]
            elif name == "dropped":
                value = [
                    dict(item) if isinstance(item, Mapping) else item
                    for item in (value or [])
                ]
            out[name] = value
        return out

    @classmethod
    def from_dict(cls, data: Mapping[str, Any]) -> "SelectionResult":
        payload = {name: data[name] for name in SELECTION_RESULT_FIELDS if name in data}
        if "selected" in payload:
            selected = payload["selected"]
            if selected is None:
                payload["selected"] = []
            elif isinstance(selected, list):
                payload["selected"] = [
                    Pin.from_dict(pin) if isinstance(pin, Mapping) else pin
                    for pin in selected
                ]
        if "dropped" in payload:
            dropped = payload["dropped"]
            if dropped is None:
                payload["dropped"] = []
            elif isinstance(dropped, list):
                payload["dropped"] = [
                    dict(item) if isinstance(item, Mapping) else item
                    for item in dropped
                ]
        return cls(**payload)


def pin_key(pin: "Pin | Mapping[str, Any]") -> str:
    """Pin identity: its ref when set, otherwise the hit_key law (backend-anchored)."""
    if isinstance(pin, Mapping):
        ref = str(pin.get("ref") or "")
    else:
        ref = str(getattr(pin, "ref", "") or "")
    if ref:
        return ref
    return hit_key(pin)
