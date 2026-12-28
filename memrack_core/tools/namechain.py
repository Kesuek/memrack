"""namechain.py — mirrored tool names and the 64-cap name chain (L4 tools).

One effective name per (provider, tool) pair:

    memrack__<provider>__<tool>
      -> at > NAME_CAP chars: mr__<provider>__<tool>
      -> still > NAME_CAP:   mr__<p>__<t>__<hash4>

The tier-3 digest is a pure function of (provider, tool) — never the
registration order — so an alias survives restarts (a changed alias would
break the prompt cache).

Laws:

- deterministic + restart-stable: the same pair yields the same effective
  name on every call, in every session;
- bounded: an effective name is never longer than NAME_CAP chars;
- collision fail-closed: a mirror set whose members would share ONE effective
  name aborts with `MirrorNameError` (subclass of `ValueError`) — never a
  silent de-duplication or a winner pick.

Pure stdlib: importable by any layer (LTM docking, the catalog proxy, the
tool registry) without pulling in a single package import.
"""

from __future__ import annotations

import hashlib
from collections.abc import Iterable, Mapping
from typing import Any

__all__ = [
    "NAME_CAP",
    "MirrorNameError",
    "ensure_unique",
    "extract_tool_name",
    "mirror_tool_name",
    "mirror_tool_names",
    "with_tool_name",
]

NAME_CAP = 64   # the hard cap for ONE mirrored tool name ("64-Cap-Kette")

# Tier-3 scaffolding: "mr__" prefix + one "__" between the two truncated
# parts + one "__" before the digest. The truncation split keeps the name at
# or under NAME_CAP by construction.
_T3_OVERHEAD = len("mr__") + 2 * len("__")

_T3_DIGEST_CHARS = 4


class MirrorNameError(ValueError):
    """The name chain cannot produce a unique effective name set.

    Fail-closed: the mirror refuses rather than silently picking or mangling a
    name.
    """


def mirror_tool_name(provider: Any, tool: Any) -> str:
    """ONE effective mirrored tool name for the (provider, tool) pair.

    Tier 1 `memrack__<provider>__<tool>`; over the cap tier 2
    `mr__<provider>__<tool>`; still over the cap tier 3
    `mr__<p>__<t>__<hash4>` where the digest derives deterministically from
    provider+tool alone and the two parts split the remaining budget evenly.
    """
    provider_text = str(provider or "")
    tool_text = str(tool or "")
    tier1 = f"memrack__{provider_text}__{tool_text}"
    if len(tier1) <= NAME_CAP:
        return tier1
    tier2 = f"mr__{provider_text}__{tool_text}"
    if len(tier2) <= NAME_CAP:
        return tier2
    digest = hashlib.sha256(
        f"{provider_text}\x1f{tool_text}".encode()
    ).hexdigest()[:_T3_DIGEST_CHARS]
    budget = max(0, NAME_CAP - _T3_OVERHEAD - len(digest))
    half = budget // 2
    return f"mr__{provider_text[:half]}__{tool_text[:half]}__{digest}"


def mirror_tool_names(provider: Any, tools: Iterable[Any] | None) -> dict[str, str]:
    """The mirror set for ONE provider: {original tool name: effective name}.

    Same chain as `mirror_tool_name` for every entry of the set; hand the
    result to `ensure_unique` before registration (fail-closed on any
    collision inside the set).
    """
    return {
        str(tool): mirror_tool_name(provider, tool) for tool in (tools or [])
    }


def ensure_unique(effective_names: Iterable[str] | None, *, origin: str = "") -> bool:
    """Fail-closed uniqueness over a set of effective mirrored names.

    Duplicated effective names in one mirror registration raise
    `MirrorNameError` instead of quietly overwriting a sibling tool. `origin`
    names what was checked so the abort is actionable.
    """
    seen: set[str] = set()
    for name in effective_names or ():
        if name in seen:
            raise MirrorNameError(
                f"mirrored tool name collision (fail-closed): {name!r} would "
                f"register twice — origin: {origin or 'unrecorded set'} "
                "(nothing is silently deduplicated)"
            )
        seen.add(name)
    return True


# ── the two tool-schema shapes the provider surface allows, read as data ────

def extract_tool_name(schema: Any) -> str | None:
    """The tool name of ONE schema, in EITHER shape.

    Both shapes are legal: the function-wrapped
    `{"type": "function", "function": {"name": ...}}` form and the flat
    `{"name": ...}` form. A nameless shape yields None (it registers under
    nothing and mirrors nothing).
    """
    if not isinstance(schema, Mapping):
        return None
    function = schema.get("function")
    if isinstance(function, Mapping) and function.get("name"):
        return str(function["name"])
    name = schema.get("name")
    return str(name) if name else None


def with_tool_name(schema: Any, new_name: str) -> Any:
    """A COPY of one schema carrying the MIRRORED name (shape-preserving).

    Only the name field is rewritten — description, parameters and the
    provider's own envelope travel through untouched (mirror, not rebuild).
    """
    if not isinstance(schema, Mapping):
        return schema
    function = schema.get("function")
    if isinstance(function, Mapping):
        out = dict(schema)
        renamed = dict(function)
        renamed["name"] = new_name
        out["function"] = renamed
        return out
    out = dict(schema)
    out["name"] = new_name
    return out
