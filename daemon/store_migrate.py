"""store_migrate.py — store directory creation and the version marker (rewrite).

The rewrite has NO legacy migration path: `ensure_store(home)` only creates the
scope directories and stamps a deterministic version marker
(`STORE_MARKER_NAME` = `store.json`, mode 0600) inside the store dir:

    {"schema": 1}

A marker naming another schema version, or a corrupt/malformed marker, is
refused with `StoreVersionError` and left untouched — never silently migrated,
rewritten or downgraded. Existing files in the store dir are never moved or
deleted by this module; the backend owns its own store files.
"""

from __future__ import annotations

import json
from typing import Any

from memrack_core.kernel import paths
from memrack_core.kernel.log import get_logger

__all__ = [
    "STORE_MARKER_NAME",
    "STORE_MODE",
    "STORE_SCHEMA",
    "StoreVersionError",
    "ensure_store",
    "read_store_version",
]

_LOG = get_logger("daemon.store_migrate")

STORE_SCHEMA: int = 1
STORE_MARKER_NAME: str = "store.json"
STORE_MODE: int = 0o600


class StoreVersionError(ValueError):
    """The store directory carries an unsupported or malformed version marker."""


def _marker_path(home: Any):
    return paths.scope_paths(home).store_dir / STORE_MARKER_NAME


def _parse_marker(raw: str, marker: Any) -> int:
    try:
        data = json.loads(raw)
    except ValueError as exc:
        raise StoreVersionError(f"corrupt store marker {marker}: {exc}") from None
    if not isinstance(data, dict):
        raise StoreVersionError(f"corrupt store marker {marker}: expected an object")
    version = data.get("schema")
    if isinstance(version, bool) or not isinstance(version, int):
        raise StoreVersionError(
            f"malformed store marker {marker}: schema must be an integer"
        )
    return version


def read_store_version(home: Any) -> int | None:
    """The stamped store schema version, None when the marker does not exist.

    Never creates directories; a corrupt or malformed marker raises
    `StoreVersionError` (read honestly, never defaulted).
    """
    marker = _marker_path(home)
    raw = paths.read_text(marker, default=None)
    if raw is None:
        return None
    return _parse_marker(raw, marker)


def ensure_store(home: Any) -> dict[str, Any]:
    """Create the scope dirs and stamp/verify the store version marker.

    Returns `{"home", "store_dir", "schema", "created"}` where `created` is
    True only when this call wrote the marker. An existing marker of another
    schema version raises `StoreVersionError` without touching the file.
    """
    sp = paths.scope_paths(home)
    sp.ensure()
    marker = sp.store_dir / STORE_MARKER_NAME
    existing = read_store_version(home)
    created = False
    if existing is None:
        text = json.dumps({"schema": STORE_SCHEMA}, indent=2, sort_keys=True) + "\n"
        paths.atomic_write_text(marker, text, mode=STORE_MODE)
        created = True
        _LOG.info("store dir ready (%s, schema %s stamped)", sp.store_dir, STORE_SCHEMA)
    elif existing != STORE_SCHEMA:
        raise StoreVersionError(
            f"unsupported store schema {existing} at {sp.store_dir}: this daemon "
            f"speaks schema {STORE_SCHEMA} (no legacy migration path)"
        )
    return {
        "home": str(sp.home),
        "store_dir": str(sp.store_dir),
        "schema": STORE_SCHEMA,
        "created": created,
    }
