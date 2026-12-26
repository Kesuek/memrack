"""Shared working-memory state for the bridge.

The hint store is the one hand-over point between channels: the tool
``memrack_recall_terms`` writes a hint for the next turn, the provider's
``queue_prefetch`` consumes it. Both derive the scope key the same way, so the
channel and the recall agree on the session.
"""

from __future__ import annotations

from pathlib import Path

from ._core import HintStore, RecallHint, ScopeKey

HINTS = HintStore()


def profile_name(home: object) -> str:
    """The serving profile's name from its home directory (``default`` when unset)."""
    if not home:
        return "default"
    name = Path(str(home)).name
    if name in ("", ".hermes"):
        return "default"
    return name


def scope_key(home: object, session_id: str) -> ScopeKey:
    """The scope every working-memory structure keys on: profile, client, session."""
    return ScopeKey(profile=profile_name(home), client="hermes", session=session_id or "")


__all__ = ["HINTS", "RecallHint", "ScopeKey", "profile_name", "scope_key"]
