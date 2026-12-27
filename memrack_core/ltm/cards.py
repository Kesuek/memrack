"""cards.py — Card as data: derived from one backend plus its manifest."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from memrack_core.kernel.contracts import Card

from .capabilities import capabilities_of

__all__ = ["card_for_backend"]

_TRUTHY_STRINGS = ("true", "yes", "on", "1")
_DEFAULT_PENDING_HINT = (
    "PROPOSED card (draft): its best_for/limits are placeholders the docking "
    "machine wrote — confirm in chat and record the reviewed texts via the "
    "card review path; until then treat its claims as unconfirmed."
)


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in _TRUTHY_STRINGS


def _nonempty_str(value: Any) -> str | None:
    text = str(value).strip() if isinstance(value, str) else ""
    return text or None


def _manifest_of(backend: Any, manifest: Mapping[str, Any] | None) -> Mapping[str, Any]:
    if manifest is not None:
        return manifest if isinstance(manifest, Mapping) else {}
    inherited = getattr(backend, "manifest", None)
    return inherited if isinstance(inherited, Mapping) else {}


def _str_list(value: Any) -> list[str]:
    if not isinstance(value, (list, tuple)):
        return []
    out: list[str] = []
    for item in value:
        text = str(item or "").strip()
        if text and text not in out:
            out.append(text)
    return out


def _live_modes(backend: Any) -> list[str] | None:
    dyn = getattr(backend, "card_modes", None)
    if callable(dyn):
        return [str(mode) for mode in (dyn() or ())]
    return None


def _attr_modes(backend: Any) -> list[str]:
    raw = getattr(backend, "search_modes", None)
    if not isinstance(raw, (list, tuple)):
        return []
    return [str(mode) for mode in raw]


def card_for_backend(backend: Any, manifest: Mapping[str, Any] | None = None) -> Card:
    """Build the Card for one backend; manifest data may override card text.

    The card never promises more than the delivery: carried modes come from
    the live `card_modes()` probe (an empty live tuple is an honest card, never
    overwritten by static or manifest claims). Manifest modes not carried by
    the live environment are reported through `declared`.
    """
    man = _manifest_of(backend, manifest)
    attr_modes = _attr_modes(backend)
    declared_modes = _str_list(man.get("search"))
    live = _live_modes(backend)
    if live is not None:
        modes = live
    elif attr_modes:
        modes = attr_modes
    elif declared_modes:
        modes = list(declared_modes)
    else:
        modes = []
    declared = sorted(set(declared_modes) - set(modes))

    name = str(getattr(backend, "name", "") or man.get("name") or "")
    best_for = str(man.get("best_for") or getattr(backend, "best_for", "") or "")
    limits = str(man.get("limits") or getattr(backend, "limits", "") or "")
    built_in = bool(getattr(backend, "built_in", False))
    origin = str(man.get("module") or "code") if man else "code"
    caps = capabilities_of(backend)

    env_gap = _nonempty_str(man.get("env_gap"))
    if not modes and env_gap is None:
        promised = declared or attr_modes
        live_gap = getattr(backend, "_vec_gap", None)
        if promised and isinstance(live_gap, str) and live_gap:
            env_gap = live_gap

    draft = True if _truthy(man.get("draft")) else None
    pending_confirmation = True if draft else None
    pending_hint = _DEFAULT_PENDING_HINT if draft else None
    if "pending_confirmation" in man and man.get("pending_confirmation") is not None:
        pending_confirmation = _truthy(man.get("pending_confirmation"))
    if "pending_hint" in man and man.get("pending_hint") is not None:
        pending_hint = str(man.get("pending_hint"))

    mirrors = man.get("mirror_tools")
    if not isinstance(mirrors, dict) or not mirrors:
        mirrors = man.get("mirrored_tools")
    mirrored_tools = dict(mirrors) if isinstance(mirrors, dict) and mirrors else None

    return Card(
        name=name,
        best_for=best_for,
        limits=limits,
        modes=modes,
        write=caps["write"],
        search=caps["search"],
        built_in=built_in,
        origin=origin,
        declared=declared,
        env_gap=env_gap,
        draft=draft,
        pending_confirmation=pending_confirmation,
        pending_hint=pending_hint,
        mirrored_tools=mirrored_tools,
        forward_turns=True if _truthy(man.get("forward_turns")) else None,
        forward_transcript=True if _truthy(man.get("forward_transcript")) else None,
        get=caps["get"],
        pages=caps["pages"],
        ingest=caps["ingest"],
    )
