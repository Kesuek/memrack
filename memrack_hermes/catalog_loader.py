"""catalog_loader.py — the host provider loader for the catalog-proxy seam.

The catalog proxy wraps an installed, INACTIVE Hermes memory provider as a
docked memrack backend. The proxy never imports the host: it asks the adapter
layer for a provider factory via
`memrack_core.ltm.backends._catalog_proxy.set_provider_loader(...)`.

This module owns that seam. `register_provider_loader()` installs a loader
that resolves one provider by name through the Hermes plugin loader
(`plugins.memory.load_memory_provider(name, register_skills=False)` — no
skill-registry side effects for inactive providers). The Hermes import lives
in `_host_loader()` (lazy) so the adapter stays importable without a Hermes
tree; any failure degrades honestly to `None` (fail-closed: the proxy never
invents a provider).

`memrack_hermes.register(ctx)` calls `register_provider_loader()` once at
plugin init.
"""

from __future__ import annotations

from typing import Any

from memrack_core.kernel.log import get_logger
from memrack_core.ltm.backends import _catalog_proxy

__all__ = [
    "load_provider",
    "register_provider_loader",
    "unregister_provider_loader",
]

_LOG = get_logger("memrack_hermes.catalog_loader")


def _host_loader() -> Any:
    """Lazy Hermes import: the host memory-provider loader callable."""
    from plugins.memory import load_memory_provider

    return load_memory_provider


def load_provider(provider_name: Any) -> Any:
    """Load ONE installed, inactive Hermes memory provider by name.

    Answers the provider instance, or `None` when the host loader is not
    importable, the provider is not installed, or the load fails — honest
    fail-closed (the proxy degrades, nothing is invented).
    """
    name = str(provider_name or "").strip()
    if not name:
        return None
    try:
        loader = _host_loader()
        return loader(name, register_skills=False)
    except Exception as exc:
        _LOG.info(
            "catalog provider %r not loadable: %s: %s",
            name,
            type(exc).__name__,
            exc,
        )
        return None


def register_provider_loader(loader: Any = None) -> Any:
    """Install the provider loader into the catalog proxy seam.

    Without an explicit `loader` the host provider loader (`load_provider`,
    which loads by name through the Hermes plugin loader) is registered.
    Returns the callable that was installed.
    """
    fn = loader if callable(loader) else load_provider
    _catalog_proxy.set_provider_loader(fn)
    return fn


def unregister_provider_loader() -> None:
    """Clear the seam (the proxy then degrades honestly: no provider invented)."""
    _catalog_proxy.set_provider_loader(None)
    return None
