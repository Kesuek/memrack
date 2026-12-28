"""memrack_core.tools — the tool surface (L4 interfaces).

One registry and one name chain for every surface: the Hermes adapter
(function-calling schemas), the daemon (REST `/v1/tools`, MCP) and the
catalog proxy all use the same specs and the same mirrored names.

- `namechain`: the 64-cap mirrored-name chain (stdlib only — LTM docking and
  the catalog proxy import it directly);
- `mirror`: the mirror map (effective <-> original) + the decision law;
- `registry`: `ToolSpec`, the 8 built-ins and `ToolRegistry` (imported lazily
  so importing `memrack_core.tools` never pulls LTM in — no import cycle with
  the docking machine, which reads `namechain`).
"""

from __future__ import annotations

from typing import Any

from memrack_core.tools import namechain
from memrack_core.tools.namechain import (
    NAME_CAP,
    MirrorNameError,
    ensure_unique,
    extract_tool_name,
    mirror_tool_name,
    mirror_tool_names,
    with_tool_name,
)

__all__ = [
    "NAME_CAP",
    "MirrorNameError",
    "ensure_unique",
    "extract_tool_name",
    "mirror",
    "mirror_tool_name",
    "mirror_tool_names",
    "namechain",
    "registry",
    "with_tool_name",
]

# registry symbols resolved on first access (lazy: keeps the package import
# free of LTM/WM imports — the docking machine imports this package).
_LAZY_REGISTRY_EXPORTS = (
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
)


def __getattr__(name: str) -> Any:
    if name == "registry" or name in _LAZY_REGISTRY_EXPORTS:
        import importlib

        registry_module = importlib.import_module("memrack_core.tools.registry")
        if name == "registry":
            return registry_module
        return getattr(registry_module, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
