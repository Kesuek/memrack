"""auth.py — loopback token (0600), bearer check and loopback-only bind guards.

The daemon binds loopback only and authenticates every `/v1/*` operation with a
Bearer token stored under the store directory (`<store_dir>/daemon.token`,
mode 0600). The token is generated once at start when the file is missing (or
empty) and reused afterwards; file permissions are re-enforced to 0600 on every
start. The token is NEVER logged: only the file path may appear in a log line.

Loopback checks:
- `require_loopback_host(host)` guards the bind host (`127.0.0.1`, `::1`,
  `localhost`; anything else is refused with ValueError).
- `is_loopback_peer(address)` checks a connection peer (IP address); a
  non-loopback peer is refused by the app before any auth decision.
"""

from __future__ import annotations

import hmac
import ipaddress
import secrets
from pathlib import Path
from typing import Any, Callable

from memrack_core.kernel import paths
from memrack_core.kernel.log import get_logger

__all__ = [
    "LOOPBACK_HOSTS",
    "TOKEN_BYTES",
    "TOKEN_FILE_NAME",
    "check_bearer",
    "ensure_token",
    "extract_bearer",
    "generate_token",
    "is_loopback_host",
    "is_loopback_peer",
    "read_token",
    "require_loopback_host",
    "token_path",
]

_LOG = get_logger("daemon.auth")

TOKEN_FILE_NAME: str = "daemon.token"
TOKEN_BYTES: int = 32
TOKEN_MODE: int = 0o600
LOOPBACK_HOSTS: tuple[str, ...] = ("127.0.0.1", "::1", "localhost")

_BEARER_SCHEME = "bearer"


def token_path(store_dir: Any) -> Path:
    """Path of the token file inside the store directory."""
    return Path(store_dir) / TOKEN_FILE_NAME


def generate_token() -> str:
    """Fresh URL-safe loopback token (never logged)."""
    return secrets.token_urlsafe(TOKEN_BYTES)


def _validate_token(token: Any) -> str:
    if not isinstance(token, str):
        raise ValueError("token must be a string")
    text = token.strip()
    if not text or any(ch.isspace() for ch in text) or not text.isascii():
        raise ValueError("token must be a non-empty ASCII string without whitespace")
    return text


def read_token(store_dir: Any) -> str | None:
    """The stored token, or None when no readable non-empty token file exists."""
    path = token_path(store_dir)
    try:
        raw = paths.read_text(path)
    except paths.PathLawError:
        return None
    if raw is None:
        return None
    token = raw.strip()
    return token or None


def _enforce_token_mode(path: Path) -> None:
    try:
        path.chmod(TOKEN_MODE)
    except OSError as exc:
        _LOG.warning("daemon token chmod failed for %s: %s", path, exc)


def ensure_token(
    store_dir: Any, *, generate: Callable[[], str] | None = None
) -> str:
    """Reuse the stored token or create a fresh one atomically with mode 0600.

    An existing non-empty token file is reused and its permissions are
    re-enforced to 0600. A missing or empty file gets a fresh token written
    atomically (0600 from the first byte). Only the path is logged.
    """
    path = token_path(store_dir)
    existing = read_token(store_dir)
    if existing is not None and existing.isascii() and not any(
        ch.isspace() for ch in existing
    ):
        _enforce_token_mode(path)
        _LOG.info("daemon token ready (%s, reused, mode 0600)", path.name)
        return existing
    token = _validate_token((generate or generate_token)())
    paths.atomic_write_text(path, token + "\n", mode=TOKEN_MODE)
    _LOG.info("daemon token ready (%s, created, mode 0600)", path.name)
    return token


def extract_bearer(header: Any) -> str | None:
    """The token part of one `Authorization: Bearer <token>` header (or None)."""
    if not isinstance(header, str):
        return None
    text = header.strip()
    if not text:
        return None
    scheme, sep, token = text.partition(" ")
    if not sep or scheme.lower() != _BEARER_SCHEME:
        return None
    token = token.strip()
    if not token or any(ch.isspace() for ch in token):
        return None
    return token


def check_bearer(header: Any, token: Any) -> bool:
    """Constant-time Bearer comparison; fails closed without a configured token."""
    if not isinstance(token, str) or not token:
        return False
    provided = extract_bearer(header)
    if provided is None:
        return False
    try:
        return hmac.compare_digest(
            provided.encode("utf-8"), token.encode("utf-8")
        )
    except Exception:
        return False


def is_loopback_host(host: Any) -> bool:
    """True for the loopback bind hosts only (`127.0.0.1`, `::1`, `localhost`)."""
    if not isinstance(host, str):
        return False
    return host.strip().lower() in LOOPBACK_HOSTS


def require_loopback_host(host: Any) -> str:
    """The normalized host when it is loopback; ValueError otherwise (fail loud)."""
    if not isinstance(host, str) or not is_loopback_host(host):
        raise ValueError(
            f"refusing non-loopback bind host {host!r}: the daemon binds loopback only"
        )
    return host.strip().lower()


def is_loopback_peer(address: Any) -> bool:
    """True when a connection peer address is a loopback IP (or hostname localhost)."""
    host: Any = address
    if isinstance(address, (tuple, list)):
        host = address[0] if address else None
    if not isinstance(host, str):
        return False
    text = host.strip().lower()
    if not text:
        return False
    if text == "localhost":
        return True
    try:
        return ipaddress.ip_address(text).is_loopback
    except ValueError:
        return False
