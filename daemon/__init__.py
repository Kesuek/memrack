"""daemon — the memrack daemon package (REST as canon, OpenAPI, auth, jobs).

L4 interfaces over `memrack_core`: the daemon is the one store owner in daemon
mode. Stdlib-only (plus `memrack_core`); it never imports Hermes.
"""

__all__ = ["DaemonApp", "create_app"]


def __getattr__(name: str):
    """Lazy package surface: `daemon.create_app` / `daemon.DaemonApp`."""
    if name in __all__:
        from . import app

        return getattr(app, name)
    raise AttributeError(f"module {__name__!r} has no attribute {name!r}")
