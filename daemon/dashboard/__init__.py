"""dashboard — the read-only daemon dashboard: static HTML page + JSON overview.

Two routes, no writes:

- `GET /` serves one self-contained HTML page (`index.html`): no external CDN,
  no external asset, no embedded data and no token — the page only exists as
  the shell that renders the four stations status / backends & cards / queue /
  telemetry from `/api/overview`. The operator pastes the daemon bearer token
  into the page field (the token is never rendered or stored by the page).
- `GET /api/overview` answers the numbers: the client status (mode/url/ok/
  rack/load_errors), the kernel `telemetry.snapshot()` (the ONE numbers
  source, schema 1) and the job-queue summary from the ingest service.

The data endpoint carries the `/v1/*` bearer law and every route is loopback
only (the app refuses a non-loopback peer before any auth decision). Secrets
never leave: `scrub_secrets` drops every mapping key that names a secret and
redacts any occurrence of the daemon token in free text.

Import law: stdlib + `memrack_core` only; `daemon.app` types are imported
lazily inside the handlers (the app imports this package at load time).
"""

from __future__ import annotations

from collections.abc import Mapping
from pathlib import Path
from typing import Any

from memrack_core.kernel import telemetry as kernel_telemetry

__all__ = [
    "INDEX_PATH",
    "REDACTED",
    "SECRET_KEY_PARTS",
    "STATIONS",
    "handle_index",
    "handle_overview",
    "index_html",
    "overview",
    "scrub_secrets",
]

STATIONS: tuple[str, ...] = ("status", "backends", "queue", "telemetry")
INDEX_PATH: Path = Path(__file__).with_name("index.html")
REDACTED: str = "[redacted]"

# Mapping keys carrying any of these parts never reach the overview payload.
SECRET_KEY_PARTS: tuple[str, ...] = (
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "authorization",
    "cookie",
    "api_key",
    "apikey",
)


def scrub_secrets(value: Any, *, token: str = "") -> Any:
    """A copy of `value` with secret-carrying keys dropped and `token` redacted.

    Mappings lose every key whose name contains a secret part; sequences are
    walked element-wise; strings get every occurrence of `token` replaced by
    `REDACTED`. The input is never mutated.
    """
    if isinstance(value, Mapping):
        out: dict[str, Any] = {}
        for key, item in value.items():
            name = str(key)
            if any(part in name.lower() for part in SECRET_KEY_PARTS):
                continue
            out[name] = scrub_secrets(item, token=token)
        return out
    if isinstance(value, (list, tuple)):
        return [scrub_secrets(item, token=token) for item in value]
    if isinstance(value, str) and token:
        return value.replace(token, REDACTED)
    return value


def index_html() -> str:
    """The static dashboard page (read from the package directory)."""
    return INDEX_PATH.read_text(encoding="utf-8")


def overview(ctx: Any) -> dict[str, Any]:
    """The dashboard JSON: status + `telemetry.snapshot()` + queue summary.

    Read-only over the client and the job service; the daemon token (when the
    context carries one) is scrubbed from every string.
    """
    status = ctx.client.status()
    if not isinstance(status, Mapping):
        raise RuntimeError("the client answered a non-object status")
    rack = status.get("rack")
    load_errors = status.get("load_errors")
    ok = bool(status.get("ok", True))
    payload: dict[str, Any] = {
        "ok": ok,
        "mode": "daemon",
        "version": ctx.version,
        "status": {
            "mode": status.get("mode"),
            "url": status.get("url"),
            "ok": ok,
            "error": status.get("error"),
            "error_kind": status.get("error_kind"),
            "load_errors": list(load_errors) if isinstance(load_errors, list) else [],
            "rack": dict(rack) if isinstance(rack, Mapping) else {},
        },
        "telemetry": kernel_telemetry.snapshot(),
        "queue": ctx.jobs.summary(),
    }
    token = getattr(ctx, "token", "")
    return scrub_secrets(payload, token=token if isinstance(token, str) else "")


def handle_index(ctx: Any, request: Any, body: Any, params: Any) -> Any:
    """`GET /` handler: the self-contained HTML page."""
    from daemon.app import Response

    html = index_html()
    return Response(
        200,
        None,
        content_type="text/html; charset=utf-8",
        raw_body=html.encode("utf-8"),
    )


def handle_overview(ctx: Any, request: Any, body: Any, params: Any) -> Any:
    """`GET /api/overview` handler: the read-only JSON overview."""
    from daemon.app import Response

    return Response(200, overview(ctx))
