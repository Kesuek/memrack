"""write.py — the write flow: deterministic target routing, honest errors, WriteCommitted.

`write_fact(backends, cards, *, kind, content, tags=None, backend=None,
session_id="", default_backend=None, target_hint=None) -> dict` is the one
atomic-fact write path of the rack (flow layer — no storage logic of its own).

Routing (deterministic, no content judgement):

  1. explicit `backend` (validated against the rack; unknown -> error + the
     registered list),
  2. else `default_backend` (config) when that backend is a rack member,
  3. else `"base-db"` when it is a rack member (the stdlib floor),
  4. else the first rack backend (sorted name order) that carries a callable
     `write`.

Capability is method presence, never a flag: the chosen backend must expose
`callable(getattr(backend, "write", None))`, otherwise the honest legacy error
with its hint returns. Kind vocabulary: `explicit` | `curated`; the legacy
vocabulary `curation` is normalized to `curated` here so a backend only ever
sees the two frozen kinds. Empty kinds default to `explicit` (legacy tool law).

The backend call always carries the full frozen keyword set:
`write(kind, content, tags=tags, target_hint=target_hint, session_id=session_id)`.
A successful write (stored or duplicate) emits one `WriteCommitted` event on
the kernel event bus; every error answer is an `{"error": ...}` dict (plus
`hint` where the legacy tool carried one) and emits nothing. Event emission is
fail-soft: a broken bus never turns a committed write into an error.

`cards` is accepted for signature symmetry with `explicit_search`; write
routing reads the backend objects (capabilities are method presence) and the
answer carries no cards slot (that slot belongs to the provider surface).

`mirror_memory_write(backend, action, target, content, metadata=None, *,
session_id="")` is the thin delegator to the backend's optional
`on_memory_write` hook: it forwards the call verbatim and returns the hook's
answer; a backend without the hook (or no backend at all) answers None. Hook
errors propagate — suppression/forward routing belongs to the caller.
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from memrack_core.kernel import events
from memrack_core.kernel.contracts import WRITE_KINDS, ContractError, ScopeKey
from memrack_core.kernel.log import get_logger

__all__ = ["mirror_memory_write", "write_fact"]

_LOG = get_logger("ltm.write")

DEFAULT_BACKEND = "base-db"
_DEFAULT_KIND = "explicit"
_LEGACY_KIND_ALIASES = {"curation": "curated"}
_HINT_KINDS = (
    "kinds: explicit|curated — episodic is Hermes-native, "
    "semantic is a SEARCH MODE (vec), not a storage destination."
)
_HINT_NO_WRITE = (
    "structural knowledge belongs as a wiki page (file tools); "
    "atomic facts: memrack_write without the backend param."
)
_HINT_NO_BACKEND = "memrack_status shows the cards"


def _normalize_kind(kind: Any) -> Any:
    if not kind:
        return _DEFAULT_KIND
    if isinstance(kind, str):
        return _LEGACY_KIND_ALIASES.get(kind, kind)
    return kind


def _registered_hint(backends: Mapping[str, Any]) -> str:
    return "registered: %s" % ", ".join(sorted(backends))


def _first_write_backend(backends: Mapping[str, Any]) -> tuple[str, Any] | None:
    for name in sorted(backends):
        backend = backends[name]
        if callable(getattr(backend, "write", None)):
            return name, backend
    return None


def _choose_target(
    backends: Mapping[str, Any],
    *,
    backend: Any,
    default_backend: Any,
) -> tuple[str, Any] | None:
    if backend:
        chosen = backends.get(backend)
        return (backend, chosen) if chosen is not None else None
    if isinstance(default_backend, str) and default_backend in backends:
        return default_backend, backends[default_backend]
    if DEFAULT_BACKEND in backends:
        return DEFAULT_BACKEND, backends[DEFAULT_BACKEND]
    return _first_write_backend(backends)


def _event_scope(session_id: Any) -> ScopeKey:
    try:
        return ScopeKey(session=session_id if isinstance(session_id, str) else "")
    except ContractError:
        return ScopeKey()


def _emit_write_committed(
    name: str, result: Mapping[str, Any], kind: str, session_id: Any
) -> None:
    target = result.get("target")
    targets = (str(target),) if isinstance(target, str) and target else ()
    ts = result.get("ts")
    event = events.WriteCommitted(
        backend=name,
        targets=targets,
        kind=kind,
        scope=_event_scope(session_id),
        ts=ts if isinstance(ts, str) else None,
    )
    try:
        events.BUS.emit(event)
    except Exception as exc:  # a broken bus never un-commits a stored write
        _LOG.warning(
            "write event emission failed for %s: %s: %s",
            name,
            type(exc).__name__,
            exc,
        )


def write_fact(
    backends: Mapping[str, Any],
    cards: Mapping[str, Any] | None,
    *,
    kind: str,
    content: str,
    tags: list[str] | None = None,
    backend: str | None = None,
    session_id: str = "",
    default_backend: str | None = None,
    target_hint: str | None = None,
) -> dict[str, Any]:
    """Write one atomic fact through the rack -> backend result dict or error dict.

    See the module docstring for the routing order, the kind law, the frozen
    backend call shape and the `WriteCommitted` event.
    """
    if not isinstance(backends, Mapping):
        raise TypeError(
            "backends must be a mapping name -> backend, got %s"
            % type(backends).__name__
        )
    if cards is not None and not isinstance(cards, Mapping):
        raise TypeError(
            "cards must be a mapping name -> card (or None), got %s"
            % type(cards).__name__
        )
    text = content.strip() if isinstance(content, str) else str(content or "").strip()
    if not text:
        return {"error": "content required"}
    normalized_kind = _normalize_kind(kind)
    if normalized_kind not in WRITE_KINDS:
        return {"error": "kind %r is not a write kind" % normalized_kind, "hint": _HINT_KINDS}
    if backend and backend not in backends:
        return {
            "error": "unknown backend %r" % backend,
            "hint": _registered_hint(backends),
        }
    chosen = _choose_target(
        backends, backend=backend, default_backend=default_backend
    )
    if chosen is None:
        return {
            "error": "no backend for kind %r in the rack" % normalized_kind,
            "hint": _HINT_NO_BACKEND,
        }
    name, target = chosen
    write_fn = getattr(target, "write", None)
    if not callable(write_fn):
        return {
            "error": "backend %r does not carry an atomic write" % name,
            "hint": _HINT_NO_WRITE,
        }
    try:
        result = write_fn(
            normalized_kind,
            text,
            tags=tags,
            target_hint=target_hint,
            session_id=session_id,
        )
        assert isinstance(result, dict), "backend write must report a dict"
    except Exception as exc:
        return {"error": "write failed: %s: %s" % (type(exc).__name__, exc)}
    out = dict(result)
    _emit_write_committed(name, out, normalized_kind, session_id)
    return out


def mirror_memory_write(
    backend: Any,
    action: str,
    target: str,
    content: str,
    metadata: dict[str, Any] | None = None,
    *,
    session_id: str = "",
):
    """Thin delegator to `backend.on_memory_write` (only when the hook exists).

    Returns the hook's answer verbatim; None when there is no backend or the
    backend carries no callable `on_memory_write` hook (the optional-hook
    contract: a silent skip). Hook errors propagate unchanged.
    """
    if backend is None:
        return None
    hook = getattr(backend, "on_memory_write", None)
    if not callable(hook):
        return None
    return hook(action, target, content, metadata=metadata, session_id=session_id)
