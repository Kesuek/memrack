"""memrack_hermes — the Hermes adapter (L5): provider bridge, context engine, catalog loader.

Only this package may import Hermes (`agent.*`, `hermes_*`, `plugins.*`); the
core (`memrack_core`) stays Hermes-free.

This module is the plugin entry and owns the mode resolution: the adapter
asks `memrack_core.client.resolve` / `make_client` and never inspects the
mode itself — the embedded store and the daemon are driven through the same
client contract. Tool declarations come from `memrack_core.tools.registry`
(one registry for every surface).

`register(ctx)` binds the pieces at plugin load:
- the MemoryProvider (hooks -> client/flows),
- the ContextEngine (when the plugin context accepts one — Form A),
- the catalog-proxy provider loader seam (installed, inactive Hermes
  providers loadable by name).
"""

from __future__ import annotations

from typing import Any

__version__ = "0.13.0.dev0"
PLUGIN_NAME = "memrack"

__all__ = [
    "PLUGIN_NAME",
    "__version__",
    "build_client",
    "catalog_loader",
    "context_engine",
    "provider",
    "register",
    "resolve_mode",
    "tool_registry",
    "tool_schemas",
]


def resolve_mode(
    home: Any, config: Any = None, *, timeout: float | None = None
) -> tuple[str, str | None]:
    """The one mode resolution for this profile: `(mode, daemon_url)`.

    Delegates to `memrack_core.client.resolve` (embedded / daemon / degraded;
    a configured but unreachable daemon is reported as `degraded`, never a
    silent local fallback).
    """
    from memrack_core import client as client_module

    if timeout is None:
        timeout = client_module.DEFAULT_HEALTH_TIMEOUT_S
    if config is None:
        from memrack_core.kernel import config as kernel_config

        config = kernel_config.load_config(home)
    return client_module.resolve(home, config, timeout=timeout)


def build_client(
    home: Any,
    config: Any = None,
    *,
    session_id: str = "",
    timeout: float | None = None,
) -> Any:
    """Build the client the resolved mode asks for (`make_client`).

    `daemon` -> HTTP client against the resolved URL; `degraded` -> honest
    error client (no store touched); `embedded` -> the in-process store owner.
    """
    from memrack_core import client as client_module
    from memrack_core.kernel import config as kernel_config

    if timeout is None:
        timeout = client_module.DEFAULT_HEALTH_TIMEOUT_S
    if config is None:
        config = kernel_config.load_config(home)
    return client_module.make_client(
        home, config, session_id=session_id, timeout=timeout
    )


def tool_registry(
    client: Any,
    *,
    hermes_home: Any = None,
    session_id: str = "",
    wm: Any = None,
    offers: Any = None,
    loader: Any = None,
    review_fn: Any = None,
) -> Any:
    """The `ToolRegistry` from `memrack_core.tools.registry` wired to `client`."""
    from memrack_core.tools.registry import builtin_registry

    return builtin_registry(
        client,
        hermes_home=hermes_home,
        session_id=session_id,
        wm=wm,
        offers=offers,
        loader=loader,
        review_fn=review_fn,
    )


def tool_schemas(client: Any, **kwargs: Any) -> list[dict[str, Any]]:
    """Function-calling schemas for the built-in tool surface."""
    return tool_registry(client, **kwargs).schemas()


def register(ctx: Any) -> None:
    """Plugin loader entry: bind the adapter pieces onto the host context.

    One shared session WM store connects both halves: the provider's
    `prefetch()` fills it, the context engine's `select_context()` reads the
    same pins (and skips a block the prefetch rail already delivered — no
    double injection). The catalog-proxy provider loader seam is installed
    here as well, so an installed, inactive Hermes provider is loadable by
    the docking machine.
    """
    from memrack_core.kernel.log import get_logger

    from . import catalog_loader, context_engine, provider

    store = provider.SessionWmStore()
    register_provider = getattr(ctx, "register_memory_provider", None)
    if callable(register_provider):
        register_provider(provider.MemrackMemoryProvider(store=store))
    register_engine = getattr(ctx, "register_context_engine", None)
    if callable(register_engine):
        try:
            register_engine(context_engine.MemrackContextEngine(store=store))
        except Exception as exc:
            # one engine per process: a second registration is refused by the host
            get_logger("memrack_hermes").warning(
                "context engine registration refused: %s: %s",
                type(exc).__name__,
                exc,
            )
    catalog_loader.register_provider_loader()
    return None


from . import catalog_loader, context_engine, provider  # noqa: E402  (after the entry helpers)
