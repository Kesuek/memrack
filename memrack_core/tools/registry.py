"""registry.py — the tool surface: `ToolSpec`, the 8 built-ins, dispatch.

One registry for every surface: the Hermes adapter turns the specs into
function-calling schemas, the daemon serves REST `/v1/tools` and MCP from the
same registry, and handlers are THIN over the client and the LTM/WM APIs —
this module owns the names, the schemas and the answers' field names, never a
second search/write/dock implementation.

The 8 built-ins (names, parameter schemas and descriptions unchanged from the
old provider surface):

    memrack_search       -> client.search(SearchRequest)   (explicit search flow)
    memrack_write        -> client.write(kind, content, ...) (write routing)
    memrack_status       -> client.status()                (rack status + telemetry)
    memrack_import       -> client.write per builtin-memory entry (idempotent)
    memrack_dock         -> ltm.docking dock_list / dock / dock_show / dock_remove
    memrack_vec_add      -> the rack's vec backend add_source
    memrack_buffer_read  -> the session's WM ops summary (pinboard snapshot)
    memrack_card_review  -> the docked card review (review_fn seam over review_card)

Answers are plain dicts (JSON-shaped, old field names); `ToolSpec.render`
turns one into JSON text for surfaces that speak text (the Hermes adapter).
An unknown tool name raises `UnknownToolError` (a `KeyError`) — fail-closed,
never a guessed tool.

Import law: stdlib + memrack_core only; no `agent`/`hermes_*`/`plugins` and no
legacy monolith module.
"""

from __future__ import annotations

import hashlib
import json
import re
from collections.abc import Callable, Iterable, Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import TYPE_CHECKING, Any

from memrack_core.flows.explicit_search import rack_parts
from memrack_core.kernel import paths as kernel_paths
from memrack_core.kernel.contracts import (
    DEFAULT_LIMIT,
    MODE_ALL,
    WRITE_KINDS,
    ContractError,
    SearchRequest,
    utc_now_iso,
)
from memrack_core.ltm import docking

if TYPE_CHECKING:  # typing only: the registry never imports the runtime client eagerly
    from memrack_core.client import MemoryClient

__all__ = [
    "BUILTIN_DESCRIPTIONS",
    "BUILTIN_PARAMS",
    "BUILTIN_TOOL_NAMES",
    "ToolRegistry",
    "ToolSpec",
    "UnknownToolError",
    "builtin_registry",
    "builtin_tool_specs",
    "review_card",
    "schemas",
]

# The built-in order is part of the surface (the old provider appended them in
# exactly this order).
BUILTIN_TOOL_NAMES: tuple[str, ...] = (
    "memrack_search",
    "memrack_write",
    "memrack_status",
    "memrack_import",
    "memrack_dock",
    "memrack_vec_add",
    "memrack_buffer_read",
    "memrack_card_review",
)

# Parameter schemas verbatim from the old provider surface. The search mode
# enum stays the documented function-calling vocabulary; the runtime modes are
# whatever the rack's cards carry (the search flow refuses an uncarried mode
# honestly).
BUILTIN_PARAMS: dict[str, dict[str, Any]] = {
    "memrack_search": {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "mode": {
                "type": "string",
                "enum": ["fts", "vec", "pointers", "episodic", "all"],
                "default": "all",
            },
            "backend": {"type": "string"},
            "limit": {"type": "integer", "default": DEFAULT_LIMIT},
        },
        "required": ["query"],
        "additionalProperties": False,
    },
    "memrack_write": {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "backend": {"type": "string"},
            "kind": {"type": "string", "enum": list(WRITE_KINDS), "default": "explicit"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["content"],
        "additionalProperties": False,
    },
    "memrack_status": {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    },
    "memrack_import": {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["memory", "user", "both"],
                "default": "both",
            },
        },
        "required": [],
        "additionalProperties": False,
    },
    "memrack_dock": {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "offer", "show", "probe", "refresh", "remove"],
                "default": "list",
            },
            "provider": {"type": "string"},
        },
        "required": [],
        "additionalProperties": False,
    },
    "memrack_vec_add": {
        "type": "object",
        "properties": {
            "source_ref": {
                "type": "string",
                "description": "stable reading reference, e.g. a wiki path or a file path",
            },
            "text": {"type": "string"},
            "path": {
                "type": "string",
                "description": ".md/.txt read to text, .pdf via pypdf "
                "(optional dep; fail loud when missing)",
            },
            "chunk_chars": {"type": "integer", "default": 1200},
            "chunk_overlap": {"type": "integer", "default": 0},
            "pages": {"type": "integer", "description": "pdf-only: limit to the first N pages"},
        },
        "required": ["source_ref"],
        "additionalProperties": False,
    },
    "memrack_buffer_read": {
        "type": "object",
        "properties": {"limit": {"type": "integer", "default": 12}},
        "required": [],
        "additionalProperties": False,
    },
    "memrack_card_review": {
        "type": "object",
        "properties": {
            "backend": {
                "type": "string",
                "description": "the DOCKED backend's card name",
            },
            "best_for": {
                "type": "string",
                "description": "the reviewed, final best_for text",
            },
            "limits": {
                "type": "string",
                "description": "the reviewed, final limits text",
            },
        },
        "required": ["backend", "best_for", "limits"],
        "additionalProperties": False,
    },
}

# Descriptions verbatim from the old provider surface.
BUILTIN_DESCRIPTIONS: dict[str, str] = {
    "memrack_search": (
        "Search the memory-rack: hybrid fan-out across all backends and search "
        "modes (default mode=all), or target one backend/mode. Returns hits with "
        "target references (wiki path/L42 etc.) for whole-page follow-up reading."
    ),
    "memrack_write": (
        "Store one atomic fact (one sentence) in the memory-rack; the agent chooses "
        "the destination backend via the rack card (default: base-db). Structural "
        "knowledge belongs in wiki pages (file tools), not here."
    ),
    "memrack_status": (
        "Rack inventory: backends with card (best_for/limits/modes), heat counters, "
        "gaps (engines that degraded), parked/uninstalled-docked cards (with the "
        "retention countdown), retention removal receipts and docking errors; "
        "restored-dock receipts carry the flip-the-switch-to-reactivate hint and "
        "switch_consistency names every store switch the grace law flipped off."
    ),
    "memrack_import": (
        "Import the builtin memory's legacy entries (MEMORY.md/USER.md, §-delimited) "
        "as fact rows — idempotent via hash-dedupe. Migration job, once per profile."
    ),
    "memrack_vec_add": (
        "Ingest ONE document into the vec store's OWN corpus (the autonomous "
        "document store): text or a file path (.md/.txt/.pdf), mechanically chunked, "
        "batched embedded, searchable in mode vec; re-ingest of a source_ref replaces "
        "it. The corpus holds ONLY what was ingested here — not the fact ledger. "
        "With vec_ingest_async on, sources over 64 chunks queue instead (answer: "
        "status queued; a background worker embeds with checkpoints)"
    ),
    "memrack_dock": (
        "The catalog-provider docking machine: list installed, inactive catalog memory "
        "providers that could dock into the rack, show existing dock cards (with the "
        "mirrored effective tool names), run the isolated probe (action=probe writes "
        "the draft card), refresh after a provider update (drift-recheck), or remove "
        "a dock. Listing/offering never docks anything — the user decides; writes go "
        "through an explicit, decision-recorded card (fail-closed otherwise). An "
        "install that left the house parks its card instead (the uninstall grace: "
        "kept until the dock_retention_days retention — default 14 days — then "
        "removed with a per-file backup; a re-install restores it)."
    ),
    "memrack_buffer_read": (
        "Read the session's warm memory buffer: results recalled during "
        "THIS conversation, scored by recency (each hit starts at 10 and "
        "loses 1 point per turn; re-found results regain points; 0 = "
        "evicted). Read-only introspection — no fan-out, no backend "
        "queries, no heat touching, no charge. Use it to (a) spot results "
        "that have gone obsolete (low score = was hot earlier, no longer "
        "part of the current focus) and (b) find threads worth digging "
        "into (persistently high scores = topics that keep returning "
        "across turns). For actual recall with fresh backend results use "
        "memrack_search — the buffer is a relevance view over "
        "already-recalled hits, never a substitute; hits are marked "
        "cached and may lag store state."
    ),
    "memrack_card_review": (
        "Confirm one docked provider's PROPOSED card after the chat "
        "agreement: sets the reviewed best_for/limits texts VERBATIM "
        "(backend=<dock name>), clears the draft marker and records one "
        "chat-confirm revision. An unknown backend or empty texts is an "
        "honest error; a reviewed card is drift-recheck-immun."
    ),
}

_BUFFER_READ_NOTE = (
    "read-only view of THIS session's warm buffer — decay 10 → −1/turn → 0 = "
    "evicted; a low score marks results that went obsolete, a persistently "
    "high score marks a topic worth digging into. Fresh recall stays "
    "memrack_search's job."
)

_VEC_ADD_KEYS = ("source_ref", "text", "path", "chunk_chars", "chunk_overlap", "pages")

_IMPORT_SOURCE_CHOICES = ("memory", "user", "both")
_IMPORT_FILES = {
    "memory": (("MEMORY.md", "builtin:MEMORY.md"),),
    "user": (("USER.md", "builtin:USER.md"),),
    "both": (("MEMORY.md", "builtin:MEMORY.md"), ("USER.md", "builtin:USER.md")),
}

_CARD_SUFFIXES = (".yaml", ".yml")

_HINT_KINDS = (
    "kinds: explicit|curated — episodic is Hermes-native, semantic is a SEARCH "
    "MODE (vec), not a storage destination."
)


# ── ToolSpec + registry ──────────────────────────────────────────────────────


@dataclass(frozen=True)
class ToolSpec:
    """ONE tool on the surface: name, description, parameter schema, handler.

    `handler(args) -> answer` receives the plain argument dict and returns the
    JSON-shaped answer (dict) the surface serves; `schema()` renders the
    function-calling schema, `render()` the JSON text answer (Hermes).
    """

    name: str
    description: str
    params_schema: Mapping[str, Any]
    handler: Callable[[Mapping[str, Any]], Any]

    def __post_init__(self) -> None:
        if not isinstance(self.name, str) or not self.name.strip():
            raise ValueError("a tool spec needs a name")
        if not callable(self.handler):
            raise TypeError("a tool spec needs a callable handler")

    def schema(self) -> dict[str, Any]:
        """The function-calling schema (OpenAI shape) for this tool."""
        return {
            "type": "function",
            "function": {
                "name": self.name,
                "description": self.description,
                "parameters": dict(self.params_schema),
            },
        }

    def invoke(self, args: Mapping[str, Any] | None = None) -> Any:
        """Call the handler with a plain dict of arguments."""
        return self.handler(dict(args or {}))

    def render(self, args: Mapping[str, Any] | None = None) -> str:
        """Call the handler and render the answer as JSON text."""
        return json.dumps(self.invoke(args), indent=2, ensure_ascii=False)


class UnknownToolError(KeyError):
    """A tool name the registry does not carry (fail-closed, nothing guessed)."""


class ToolRegistry:
    """An ordered set of `ToolSpec`s: schemas + dispatch by name."""

    def __init__(self, specs: Iterable[ToolSpec] | None = None) -> None:
        self._specs: dict[str, ToolSpec] = {}
        for spec in specs or ():
            self.register(spec)

    def register(self, spec: ToolSpec) -> ToolSpec:
        if not isinstance(spec, ToolSpec):
            raise TypeError(
                f"the registry carries ToolSpec objects, got {type(spec).__name__}"
            )
        if spec.name in self._specs:
            raise ValueError(
                f"tool {spec.name!r} is already registered (fail-closed: "
                "nothing is silently replaced)"
            )
        self._specs[spec.name] = spec
        return spec

    def _known_names(self) -> str:
        return ", ".join(sorted(self._specs)) or "(none)"

    def get(self, name: Any) -> ToolSpec | None:
        return self._specs.get(str(name or ""))

    def names(self) -> list[str]:
        return sorted(self._specs)

    def schemas(self) -> list[dict[str, Any]]:
        return [spec.schema() for spec in self._specs.values()]

    def dispatch(self, name: Any, args: Mapping[str, Any] | None = None) -> Any:
        spec = self._specs.get(str(name or ""))
        if spec is None:
            raise UnknownToolError(
                f"unknown memrack tool {str(name or '')!r} (fail-closed: nothing "
                f"dispatched) — known: {self._known_names()}"
            )
        return spec.invoke(args)

    def render(self, name: Any, args: Mapping[str, Any] | None = None) -> str:
        spec = self._specs.get(str(name or ""))
        if spec is None:
            raise UnknownToolError(
                f"unknown memrack tool {str(name or '')!r} (fail-closed: nothing "
                f"rendered) — known: {self._known_names()}"
            )
        return spec.render(args)

    def __contains__(self, name: object) -> bool:
        return str(name or "") in self._specs

    def __len__(self) -> int:
        return len(self._specs)

    def __iter__(self) -> Any:
        return iter(self._specs.values())


def schemas(specs: ToolSpec | Iterable[ToolSpec] | ToolRegistry) -> list[dict[str, Any]]:
    """Function-calling schemas for `specs` (a registry, one spec or a list)."""
    if isinstance(specs, ToolRegistry):
        return specs.schemas()
    if isinstance(specs, ToolSpec):
        return [specs.schema()]
    return [spec.schema() for spec in specs or ()]


# ── handlers: thin over the client + the LTM/WM APIs ─────────────────────────


def _answer_mapping(answer: Any) -> Any:
    """An answer is a mapping; anything else is wrapped honestly, never lost."""
    if isinstance(answer, Mapping):
        return dict(answer)
    return {"result": answer}


def _handle_search(client: MemoryClient, args: Mapping[str, Any]) -> dict[str, Any]:
    """Explicit search: validate the arguments, then hand the request to the client."""
    payload: dict[str, Any] = {"query": args.get("query") or ""}
    mode = args.get("mode")
    payload["mode"] = MODE_ALL if mode in (None, "") else str(mode).strip()
    backend = args.get("backend")
    if backend not in (None, ""):
        payload["backend"] = str(backend).strip()
    raw_limit = args.get("limit")
    if raw_limit not in (None, ""):
        try:
            payload["limit"] = int(raw_limit)
        except (TypeError, ValueError):
            return {
                "error": "limit must be an integer (1-32)",
                "hint": f"omitting it uses the default of {DEFAULT_LIMIT}",
                "error_kind": "invalid_request",
            }
    try:
        request = SearchRequest.from_dict(payload)
    except ContractError as exc:
        return {"error": str(exc), "error_kind": "invalid_request"}
    return client.search(request)


def _handle_write(
    client: MemoryClient, args: Mapping[str, Any], *, session_id: str = ""
) -> dict[str, Any]:
    content = str(args.get("content") or "").strip()
    if not content:
        return {"error": "content required"}
    kind = str(args.get("kind") or "explicit").strip()
    if kind == "curation":  # legacy vocabulary — tolerated, stored as curated
        kind = "curated"
    if kind not in WRITE_KINDS:
        return {"error": f"kind {kind!r} is not a write kind", "hint": _HINT_KINDS}
    kwargs: dict[str, Any] = {"session_id": session_id}
    backend = args.get("backend")
    if backend not in (None, ""):
        kwargs["backend"] = str(backend).strip()
    tags = args.get("tags")
    if isinstance(tags, list):
        kwargs["tags"] = [str(tag) for tag in tags]
    try:
        out = client.write(kind, content, **kwargs)
    except Exception as exc:
        return {"error": f"write failed: {type(exc).__name__}: {exc}"}
    return _answer_mapping(out)


def _handle_status(client: MemoryClient, args: Mapping[str, Any]) -> dict[str, Any]:
    out = client.status()
    return dict(out) if isinstance(out, Mapping) else {"result": out}


def _handle_buffer_read(
    client: MemoryClient,
    args: Mapping[str, Any],
    *,
    session_id: str = "",
    wm: Any = None,
) -> dict[str, Any]:
    """The session's warm buffer view: `wm.ops.summary` over the pinboard snapshot."""
    try:
        limit = int(args.get("limit") or 12)
    except (TypeError, ValueError):
        limit = 12
    limit = max(1, min(limit, 32))
    ops = wm
    if ops is None:
        factory = getattr(client, "wm", None)
        if callable(factory):
            try:
                ops = factory(session_id)
            except Exception as exc:
                return {
                    "error": f"session buffer unavailable: {type(exc).__name__}: {exc}",
                    "enabled": False,
                }
    if ops is None:
        return {
            "error": "session buffer is not available in this client mode",
            "hint": "the session buffer lives in the embedded client — the "
            "daemon client has no session buffer to read",
            "enabled": False,
        }
    summary = getattr(ops, "summary", None)
    if not callable(summary):
        return {"error": "session buffer exposes no summary view", "enabled": False}
    out = dict(summary(limit=limit))
    out["enabled"] = True
    out["note"] = _BUFFER_READ_NOTE
    return out


def _rack_backend(client: MemoryClient, name: str) -> Any:
    """One backend of the embedded client's rack, or None (no rack / not carried)."""
    try:
        rack = getattr(client, "rack", None)
    except Exception:
        return None
    if rack is None:
        return None
    try:
        backends, _cards = rack_parts(rack)
    except TypeError:
        return None
    return backends.get(name)


def _handle_vec_add(client: MemoryClient, args: Mapping[str, Any]) -> dict[str, Any]:
    """Ingest ONE document into the vec store's own corpus (the backend's add_source)."""
    engine = _rack_backend(client, "vec")
    if engine is None or not callable(getattr(engine, "add_source", None)):
        return {
            "error": "the vec backend is not in the rack (toggle 'vec_in_rack' on "
            "in the memrack config)",
            "hint": "memrack_status shows the cards",
        }
    payload: dict[str, Any] = {}
    for key in _VEC_ADD_KEYS:
        value = args.get(key)
        if value not in (None, ""):
            payload[key] = value
    if "source_ref" not in payload:
        return {
            "error": "source_ref required (a stable reading reference, e.g. the "
            "wiki path or file path of the document)",
            "hint": "text OR path carries the document itself",
        }
    if ("text" in payload) == ("path" in payload):
        return {
            "error": "exactly ONE of text/path is required",
            "hint": "pass the document as text or as a file path",
        }
    try:
        out = engine.add_source(**payload)
    except Exception as exc:
        return {
            "error": f"vec ingest failed: {type(exc).__name__}: {exc}",
            "source_ref": payload.get("source_ref"),
        }
    return _answer_mapping(out)


def _handle_dock(
    args: Mapping[str, Any],
    *,
    hermes_home: Any = None,
    offers: Any = None,
    loader: Any = None,
) -> dict[str, Any]:
    """`memrack_dock`: one machine, four sub-verbs (list/offer/probe/show/refresh/remove)."""
    action = str(args.get("action") or "list").strip().lower()
    provider = str(args.get("provider") or "").strip()
    if action == "list":
        return docking.dock_list(offers=offers, hermes_home=hermes_home)
    if not provider:
        return {
            "error": f"provider required for action {action!r}",
            "hint": "actions: list (no args) | offer | probe | show | refresh | "
            "remove (+ provider)",
        }
    if action in ("offer", "probe", "refresh"):
        return docking.dock(
            provider,
            probe=(action == "probe"),
            refresh=(action == "refresh"),
            loader=loader,
            offers=offers,
            hermes_home=hermes_home,
        )
    if action == "show":
        return docking.dock_show(provider, hermes_home=hermes_home)
    if action == "remove":
        return docking.dock_remove(provider, hermes_home=hermes_home)
    return {
        "error": f"unknown dock action {action!r}",
        "hint": "actions: list | offer | probe | show | refresh | remove",
    }


def review_card(
    provider_name: Any, best_for: Any, limits: Any, *, hermes_home: Any = None
) -> dict[str, Any]:
    """The `memrack_card_review` card writer over the docking machine's card law.

    The reviewed `best_for`/`limits` texts land VERBATIM on the docked card
    (backends.d/<provider>.yaml beside its shim), the `draft` marker clears and
    ONE chat-confirm revision is recorded (`{"timestamp", "source"}`). An
    unknown card name, a parked card or an empty text is a controlled error
    answer — nothing written, the card file stays untouched (fail-closed).
    The write goes through the kernel's atomic 0600 write; the card's recorded
    decisions travel through unchanged (a reviewed card is drift-recheck-immun).
    """
    name = str(provider_name or "").strip()
    best = "" if best_for is None else str(best_for)
    lim = "" if limits is None else str(limits)
    if not name:
        return {
            "error": "card review needs the docked backend's name",
            "hint": "memrack_status cards name the docked backends",
        }
    if not best.strip() or not lim.strip():
        return {
            "error": "card review needs BOTH texts non-empty: best_for and "
            "limits (empty or whitespace-only refuses — the card never gets "
            "an empty claim)",
            "provider": name,
        }
    for suffix in _CARD_SUFFIXES:
        try:
            docking.resolve_dock_path(name, hermes_home=hermes_home, suffix=suffix)
        except docking.DockNameError as exc:
            return {
                "provider": name,
                "error": f"{exc}",
                "hint": "memrack_status cards name the docked backends",
            }
    dock_dir = docking.docked_dir(hermes_home)
    card_path = None
    for suffix in _CARD_SUFFIXES:
        candidate = dock_dir / (name + suffix)
        if candidate.exists():
            card_path = candidate
            break
    if card_path is None:
        for suffix in _CARD_SUFFIXES:
            if (dock_dir / f"disabled-{name}{suffix}").exists():
                return {
                    "error": f"the card of {name!r} is parked (toggled out of the "
                    "rack) — restore its membership first",
                    "provider": name,
                }
        return {
            "error": f"no dock card on file for {name!r}",
            "hint": "memrack_status cards name the docked backends — the review "
            "writes an EXISTING card, never a new one",
        }
    import yaml  # lazy: optional dependency, needed only to rewrite one card

    try:
        card = yaml.safe_load(card_path.read_text(encoding="utf-8"))
    except Exception as exc:
        return {
            "provider": name,
            "error": f"unreadable card {card_path.name}: {type(exc).__name__}: "
            f"{exc} (fail-closed — nothing written)",
        }
    if not isinstance(card, dict):
        return {
            "provider": name,
            "error": f"card {card_path.name} carries no mapping (fail-closed — "
            "nothing written)",
        }
    card["best_for"] = best
    card["limits"] = lim
    card.pop("draft", None)
    prior = card.get("revisions")
    revisions = list(prior) if isinstance(prior, list) else []
    revisions.append({"timestamp": utc_now_iso(), "source": "chat-confirm"})
    card["revisions"] = revisions
    kernel_paths.atomic_write_text(
        card_path,
        yaml.dump(card, default_flow_style=False, allow_unicode=True, sort_keys=False),
    )
    return {
        "provider": name,
        "status": "reviewed",
        "card": card_path.name,
        "best_for": best,
        "limits": lim,
        "revisions": len(revisions),
        "note": "reviewed texts set verbatim, draft cleared, one chat-confirm "
        "revision recorded; the card is now drift-recheck-immun (a refresh never "
        "touches these texts)",
    }


def _handle_card_review(
    args: Mapping[str, Any],
    *,
    hermes_home: Any = None,
    review_fn: Any = None,
) -> dict[str, Any]:
    reviewer = review_fn if callable(review_fn) else review_card
    try:
        out = reviewer(
            args.get("backend"),
            args.get("best_for"),
            args.get("limits"),
            hermes_home=hermes_home,
        )
    except Exception as exc:
        return {"error": f"card review failed: {type(exc).__name__}: {exc}"}
    return _answer_mapping(out)


def _handle_import(
    client: MemoryClient, args: Mapping[str, Any], *, hermes_home: Any = None
) -> dict[str, Any]:
    """Import the builtin memory files (MEMORY.md/USER.md, §-delimited) as facts.

    Idempotent via hash-dedupe: each entry's target identifies THE ENTRY
    (`builtin:<file>#<hash8>`) so the RRF merge never collapses N hits into
    one. One job per profile; missing files are reported honestly.
    """
    source = str(args.get("source") or "both")
    if source not in _IMPORT_SOURCE_CHOICES:
        return {"error": "source: memory|user|both"}
    home = (
        Path(hermes_home).expanduser()
        if hermes_home
        else kernel_paths.default_hermes_home()
    )
    mem_dir = home / "memories"
    report: dict[str, Any] = {"imported": 0, "duplicates": 0, "files": [], "errors": []}
    for fname, prefix in _IMPORT_FILES[source]:
        path = mem_dir / fname
        if not path.exists():
            report["files"].append(
                {
                    "file": fname,
                    "entries": 0,
                    "imported": 0,
                    "duplicates": 0,
                    "note": "not present",
                }
            )
            continue
        raw = path.read_text(encoding="utf-8", errors="replace")
        # CRLF-safe §-split (Windows-edited memory files split, too)
        entries = [
            entry.strip()
            for entry in re.split(r"\r?\n\u00a7\r?\n", raw)
            if len(entry.strip()) >= 10
        ]
        file_imported = file_dup = 0
        for entry in entries:
            try:
                tag_hash = hashlib.sha256(entry.encode("utf-8")).hexdigest()[:8]
                out = client.write(
                    "explicit",
                    entry,
                    tags=["import:" + fname],
                    target_hint=f"{prefix}#{tag_hash}",
                )
                status = out.get("status") if isinstance(out, Mapping) else None
                if status == "stored":
                    report["imported"] += 1
                    file_imported += 1
                else:
                    report["duplicates"] += 1
                    file_dup += 1
            except Exception as exc:
                report["errors"].append({"file": fname, "error": str(exc)[:80]})
        report["files"].append(
            {
                "file": fname,
                "entries": len(entries),
                "imported": file_imported,
                "duplicates": file_dup,
            }
        )
    return report


# ── the built-in surface ─────────────────────────────────────────────────────


def builtin_tool_specs(
    client: MemoryClient,
    *,
    hermes_home: Any = None,
    session_id: str = "",
    wm: Any = None,
    offers: Any = None,
    loader: Any = None,
    review_fn: Any = None,
) -> list[ToolSpec]:
    """The 8 built-in `ToolSpec`s wired to `client` (and the WM/docking seams).

    Handlers are thin closures over the client: `search`/`write`/`status` go to
    the client, `buffer_read` reads the session WM summary, `vec_add` calls the
    rack's vec backend, `dock`/`card_review` drive the docking machine and
    `import` writes the builtin-memory entries through the client's write path.
    """
    sid = str(session_id or "")
    return [
        ToolSpec(
            "memrack_search",
            BUILTIN_DESCRIPTIONS["memrack_search"],
            BUILTIN_PARAMS["memrack_search"],
            lambda args: _handle_search(client, args),
        ),
        ToolSpec(
            "memrack_write",
            BUILTIN_DESCRIPTIONS["memrack_write"],
            BUILTIN_PARAMS["memrack_write"],
            lambda args: _handle_write(client, args, session_id=sid),
        ),
        ToolSpec(
            "memrack_status",
            BUILTIN_DESCRIPTIONS["memrack_status"],
            BUILTIN_PARAMS["memrack_status"],
            lambda args: _handle_status(client, args),
        ),
        ToolSpec(
            "memrack_import",
            BUILTIN_DESCRIPTIONS["memrack_import"],
            BUILTIN_PARAMS["memrack_import"],
            lambda args: _handle_import(client, args, hermes_home=hermes_home),
        ),
        ToolSpec(
            "memrack_dock",
            BUILTIN_DESCRIPTIONS["memrack_dock"],
            BUILTIN_PARAMS["memrack_dock"],
            lambda args: _handle_dock(
                args, hermes_home=hermes_home, offers=offers, loader=loader
            ),
        ),
        ToolSpec(
            "memrack_vec_add",
            BUILTIN_DESCRIPTIONS["memrack_vec_add"],
            BUILTIN_PARAMS["memrack_vec_add"],
            lambda args: _handle_vec_add(client, args),
        ),
        ToolSpec(
            "memrack_buffer_read",
            BUILTIN_DESCRIPTIONS["memrack_buffer_read"],
            BUILTIN_PARAMS["memrack_buffer_read"],
            lambda args: _handle_buffer_read(
                client, args, session_id=sid, wm=wm
            ),
        ),
        ToolSpec(
            "memrack_card_review",
            BUILTIN_DESCRIPTIONS["memrack_card_review"],
            BUILTIN_PARAMS["memrack_card_review"],
            lambda args: _handle_card_review(
                args, hermes_home=hermes_home, review_fn=review_fn
            ),
        ),
    ]


def builtin_registry(client: MemoryClient, **kwargs: Any) -> ToolRegistry:
    """A `ToolRegistry` carrying 8 built-in specs wired to `client`."""
    return ToolRegistry(builtin_tool_specs(client, **kwargs))
