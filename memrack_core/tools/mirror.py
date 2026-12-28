"""mirror.py — provider tool mirroring: the map, the schemas, the dispatch.

Mirror, not rebuild: a docked provider's tool schemas surface under memrack's
namespace through the 64-cap name chain (`namechain`), and a host call by the
effective name maps back to the provider's ORIGINAL tool name. The provider
never sees the memrack namespace, and the host never reaches a provider tool
by its original name (fail-closed).

Decision law (fail-closed): mirroring happens ONLY when the decision records
"mirror" explicitly — a constructor decision (True/False), else the card's
recorded `mirror_decision` in {"mirror", "off"}, else a non-empty recorded
`mirror_tools` mapping, else OFF. An undecided provider is never mirrored.

Pure stdlib (+ `namechain`): the catalog proxy and any adapter import this
without pulling LTM in.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping
from typing import Any

from memrack_core.tools.namechain import (
    ensure_unique,
    extract_tool_name,
    mirror_tool_names,
    with_tool_name,
)

__all__ = ["MirrorMap", "mirror_enabled", "mirror_provider_tools"]

_MIRROR_WORDS = ("mirror", "off")


def mirror_enabled(decision: Any = None, *, manifest: Any = None) -> bool:
    """The mirror decision law (fail-closed, never inferred).

    Precedence: an explicit constructor `decision` wins over any card data;
    then the card's `mirror_decision` ("mirror" / "off" — the decision key
    beats a recorded mapping either way); then a non-empty recorded
    `mirror_tools` mapping (the mapping itself IS the recorded decision);
    otherwise OFF.
    """
    if decision is not None:
        if isinstance(decision, str):
            return decision.strip().lower() == "mirror"
        return bool(decision)
    card = manifest if isinstance(manifest, Mapping) else None
    if card is not None:
        recorded = card.get("mirror_decision")
        if recorded is not None:
            word = str(recorded).strip().lower()
            if word in _MIRROR_WORDS:
                return word == "mirror"
        mapping = card.get("mirror_tools")
        if isinstance(mapping, Mapping):
            return bool(mapping)
    return False


class MirrorMap:
    """Effective <-> original tool names for ONE provider's mirror set.

    Built through `namechain` (fail-closed: a mirror set whose members would
    share ONE effective name raises `MirrorNameError`, never a silent
    de-duplication or a winner pick). Carries the rewritten schemas of the
    set; `rewrite()` rewrites another schema list through the same map, and
    `dispatch()` routes one call by its effective name back to the provider.
    """

    def __init__(
        self,
        provider_name: Any,
        original_to_effective: Mapping[str, str] | None = None,
        *,
        schemas: Iterable[Any] | None = None,
        enabled: bool = True,
    ) -> None:
        self.provider_name = str(provider_name or "")
        pairs = {
            str(original): str(effective)
            for original, effective in (original_to_effective or {}).items()
        }
        ensure_unique(
            list(pairs.values()),
            origin=f"provider {self.provider_name!r} tool mirror",
        )
        self._enabled = bool(enabled)
        self._orig: dict[str, str] = pairs
        self._eff: dict[str, str] = {
            effective: original for original, effective in pairs.items()
        }
        self._schemas: list[Any] = (
            self.rewrite(list(schemas)) if schemas is not None else []
        )

    # ── construction seams ──

    @classmethod
    def from_schemas(
        cls,
        provider_name: Any,
        schemas: Iterable[Any] | None,
        *,
        origin: str = "",
        enabled: bool = True,
    ) -> MirrorMap:
        """Build the map from ONE provider's tool schema list."""
        schema_list = list(schemas or [])
        tools: list[str] = []
        for schema in schema_list:
            tool = extract_tool_name(schema)
            if tool:
                tools.append(str(tool))
        name = str(provider_name or "")
        mapping = mirror_tool_names(name, tools)
        # per-OCCURRENCE names: the same tool registered twice is itself the
        # collision case (a dict would silently collapse that; the law
        # forbids it).
        ensure_unique(
            [mapping[tool] for tool in tools],
            origin=origin or f"provider {name!r} tool mirror",
        )
        return cls(name, mapping, schemas=schema_list, enabled=enabled)

    @classmethod
    def from_provider(
        cls,
        provider_name: Any,
        provider: Any,
        *,
        origin: str = "",
        enabled: bool = True,
    ) -> MirrorMap:
        """Build the map from the provider's CURRENT tool schema list."""
        schemas: list[Any] = []
        getter = getattr(provider, "get_tool_schemas", None)
        if callable(getter):
            schemas = list(getter() or [])
        return cls.from_schemas(
            provider_name, schemas, origin=origin, enabled=enabled
        )

    # ── read side ──

    @property
    def enabled(self) -> bool:
        """Whether this map is a live mirror (decision on) or the off-state."""
        return self._enabled

    @property
    def schemas(self) -> list[Any]:
        """The rewritten schemas captured at build time (copies)."""
        return list(self._schemas)

    def original_to_effective(self) -> dict[str, str]:
        return dict(self._orig)

    def effective_to_original(self) -> dict[str, str]:
        return dict(self._eff)

    def effective_name(self, original: Any) -> str | None:
        return self._orig.get(str(original or ""))

    def original_name(self, effective: Any) -> str | None:
        return self._eff.get(str(effective or ""))

    def __contains__(self, effective: object) -> bool:
        return str(effective or "") in self._eff

    def __len__(self) -> int:
        return len(self._orig)

    def rewrite(self, schemas: Iterable[Any] | None) -> list[Any]:
        """Rewrite a schema list through this map (shape-preserving copies).

        A schema that carries no name, or whose name sits off the chain, maps
        NOWHERE and is dropped (never registered under a guessed name).
        """
        out: list[Any] = []
        for schema in schemas or ():
            tool = extract_tool_name(schema)
            if not tool:
                continue
            effective = self._orig.get(str(tool))
            if not effective:
                continue
            out.append(with_tool_name(schema, effective))
        return out

    # ── dispatch ──

    def dispatch(
        self, provider: Any, effective: Any, args: Mapping[str, Any] | None = None, **kwargs: Any
    ) -> Any:
        """Route ONE call by its effective name back to the provider.

        The provider's ORIGINAL names are rejected (they are not in the
        effective map — the host must not bypass the mirror), and so is any
        unknown name; nothing is guessed or dispatched on a miss.
        """
        name = str(effective or "")
        original = self._eff.get(name)
        if original is None:
            raise KeyError(
                f"tool {name!r} is not a registered mirrored name of "
                f"{self.provider_name!r} (fail-closed: nothing dispatched)"
            )
        if provider is None:
            raise KeyError(
                f"catalog dock {self.provider_name!r} has no provider bound"
            )
        handler = getattr(provider, "handle_tool_call", None)
        if not callable(handler):
            raise KeyError(
                f"provider {self.provider_name!r} does not answer tool calls"
            )
        return handler(original, dict(args or {}), **kwargs)


def mirror_provider_tools(
    provider_name: Any,
    provider: Any,
    *,
    decision: Any = None,
    manifest: Any = None,
) -> MirrorMap:
    """Mirror ONE provider's tools per the decision law -> `MirrorMap`.

    The decision law is applied first: an undecided or off provider yields the
    honest empty map (no schemas, nothing dispatchable). A mirror-on provider
    yields the map built from its current schemas — a colliding set raises
    `MirrorNameError` (fail-closed).
    """
    name = str(provider_name or "")
    if not mirror_enabled(decision, manifest=manifest):
        return MirrorMap(name, {}, enabled=False)
    return MirrorMap.from_provider(name, provider)
