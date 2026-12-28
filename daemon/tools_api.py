"""tools_api.py — the REST `/v1/tools` surface over the ONE tool registry.

`GET /v1/tools` answers the same `ToolSpec`s the Hermes adapter and the MCP
adapter serve: the 8 built-ins from `memrack_core.tools.registry` plus the
docked providers' mirrored tools, already rewritten under the shared 64-cap
name chain by the catalog proxy. Nothing is re-mirrored here — the daemon
reads the rack's tool surface as data (mirror, not rebuild) and dispatches a
mirrored call by its effective name through the backend's own handler.

The payload is plain JSON: `{"tools": [{"name", "description", "schema"}],
"count": n}` in registry order (built-ins first, then mirrored tools sorted by
backend name and schema order). Read-only; the route carries the `/v1/*`
bearer law.

Import law: stdlib + `memrack_core` only; `daemon.app` types are imported
lazily inside the handler (the app imports this module at load time).
"""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from memrack_core.flows.explicit_search import rack_parts
from memrack_core.tools.namechain import ensure_unique, extract_tool_name
from memrack_core.tools.registry import (
    ToolRegistry,
    ToolSpec,
    builtin_tool_specs,
)

__all__ = [
    "TOOL_ENTRY_FIELDS",
    "build_registry",
    "handle_tools",
    "mirrored_tool_specs",
    "tool_spec_payload",
    "tools_payload",
]

TOOL_ENTRY_FIELDS: tuple[str, ...] = ("name", "description", "schema")

_PARAM_KEYS: tuple[str, ...] = ("parameters", "inputSchema", "input_schema", "schema")


def _schema_parts(schema: Any) -> tuple[str | None, str, Mapping[str, Any] | None]:
    """(name, description, params) of ONE tool schema, in either legal shape.

    The function-wrapped `{"type": "function", "function": {...}}` form and the
    flat `{"name": ..., "description": ..., "inputSchema": ...}` form both
    read as data; a nameless schema carries no tool and yields None.
    """
    name = extract_tool_name(schema)
    if not name:
        return None, "", None
    if not isinstance(schema, Mapping):
        return name, "", None
    function = schema.get("function")
    source: Mapping[str, Any] = (
        function if isinstance(function, Mapping) else schema
    )
    description = str(source.get("description") or "")
    params: Mapping[str, Any] | None = None
    for key in _PARAM_KEYS:
        candidate = source.get(key)
        if isinstance(candidate, Mapping):
            params = candidate
            break
    return name, description, params


def _mirrored_spec(
    name: str,
    description: str,
    params: Mapping[str, Any] | None,
    handler: Any,
) -> ToolSpec:
    params_schema: dict[str, Any] = (
        dict(params) if params is not None else {"type": "object", "properties": {}}
    )

    def _invoke(args: Mapping[str, Any], *, _name: str = name, _handler: Any = handler) -> Any:
        return _handler(_name, dict(args or {}))

    return ToolSpec(name, description, params_schema, _invoke)


def mirrored_tool_specs(client: Any) -> list[ToolSpec]:
    """Mirrored provider tools of the rack, read through the shared name chain.

    Every rack member that exposes a tool schema surface (`tool_schemas` or
    `get_tool_schemas`) plus `handle_tool_call` contributes one spec per
    schema, dispatching by its EFFECTIVE (mirrored) name. Backends without the
    mirror surface contribute nothing. A set whose effective names collide
    aborts with `MirrorNameError` (fail-closed, nothing silently dropped).
    """
    rack = getattr(client, "rack", None)
    if rack is None:
        return []
    try:
        backends, _cards = rack_parts(rack)
    except TypeError:
        return []
    specs: list[ToolSpec] = []
    names: list[str] = []
    for backend_name in sorted(backends):
        backend = backends[backend_name]
        schemas_fn = getattr(backend, "tool_schemas", None)
        if not callable(schemas_fn):
            schemas_fn = getattr(backend, "get_tool_schemas", None)
        handler = getattr(backend, "handle_tool_call", None)
        if not callable(schemas_fn) or not callable(handler):
            continue
        for schema in list(schemas_fn() or []):
            name, description, params = _schema_parts(schema)
            if not name:
                continue
            names.append(name)
            specs.append(_mirrored_spec(name, description, params, handler))
    ensure_unique(names, origin="daemon mirrored provider tools")
    return specs


def build_registry(client: Any, *, hermes_home: Any = None, session_id: str = "") -> ToolRegistry:
    """The daemon tool registry: 8 built-ins wired to `client` + mirrored tools."""
    specs = builtin_tool_specs(
        client, hermes_home=hermes_home, session_id=session_id
    )
    specs.extend(mirrored_tool_specs(client))
    return ToolRegistry(specs)


def tool_spec_payload(spec: ToolSpec) -> dict[str, Any]:
    """One `ToolSpec` as plain JSON data: name, description, schema copy."""
    return {
        "name": spec.name,
        "description": spec.description,
        "schema": dict(spec.params_schema),
    }


def tools_payload(registry: ToolRegistry) -> dict[str, Any]:
    """The `/v1/tools` body: every spec in registry order plus the count."""
    tools = [tool_spec_payload(spec) for spec in registry]
    return {"tools": tools, "count": len(tools)}


def handle_tools(ctx: Any, request: Any, body: Any, params: Any) -> Any:
    """`GET /v1/tools` handler: the registry's specs as JSON."""
    from daemon.app import Response

    registry = build_registry(ctx.client, hermes_home=ctx.home)
    return Response(200, tools_payload(registry))
