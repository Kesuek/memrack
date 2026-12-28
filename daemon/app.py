"""app.py — the daemon REST core: stdlib HTTP server, routes, scope, OpenAPI.

REST is the canon: one handler registry describes every v1 operation and the
same registry generates `/openapi.json` deterministically (hand-authored JSON
schemas stay in this module, the route list is the single source of routes).

Endpoints (v1):

    GET  /health        loopback + auth-free health probe (client.resolve reads it)
    POST /v1/search     SearchRequest JSON -> SearchAnswer JSON
    POST /v1/write      {"kind", "content", ...write kwargs} -> backend result
    POST /v1/get        {"target"[, "backend"]} -> entry object or JSON null
    GET  /v1/status     rack status + telemetry snapshot + jobs summary
    POST /v1/ingest     enqueue one ingest source -> queued job (202)
    GET  /v1/jobs/<id>  ingest job state from the queue
    GET  /v1/tools      the tool registry as JSON (name, description, schema)
    POST /mcp           MCP over JSON-RPC (initialize, tools/list, tools/call)
    GET  /              read-only dashboard page (static shell, no data)
    GET  /api/overview  dashboard JSON: status + telemetry.snapshot() + queue
    GET  /openapi.json  OpenAPI 3 document for the routes above

Auth: the server binds loopback only (`auth.require_loopback_host`) and refuses
a non-loopback peer (`auth.is_loopback_peer`). Every `/v1/*` operation, `/mcp`
and `/api/overview` need `Authorization: Bearer <token>`; `/health`, `/`
and `/openapi.json` are free (they carry no data and no secret). The token
comes from `auth.ensure_token` (0600 under the store dir) and is never logged.
`MCP` and the dashboard read the same service layer as REST; the dashboard is
read-only (`daemon/dashboard/`) and never shows a token or secret.

ScopeKey: every operation resolves a scope from (in order) the request body's
`scope` object, the `X-Memrack-{Profile,Client,Session,Agent}` headers and the
daemon's own default scope — never guessed from anything else. An explicit
`hermes_home` (body, scope object or `X-Memrack-Home`) must name this daemon's
store home; a mismatch is refused with `scope_mismatch`. The resolved scope is
forwarded into the scan (search scope, write session_id).

Errors are honest JSON: `{"error": ..., "error_kind": ...}` with the HTTP code
(400 invalid input, 401 unauthorized, 403 forbidden, 404 unknown route/job,
405 wrong method, 413 payload too large, 500 internal error, 503 ingest
unavailable).

The daemon is the only store owner: it holds one `LocalMemoryClient` (or an
injected client) and one `JobService` ingest worker; `stop()` shuts the HTTP
server, the worker and the store down (idempotent).
"""

from __future__ import annotations

import http.server
import json
import socket
import threading
import urllib.parse
from collections.abc import Callable, Mapping
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import memrack_core
from memrack_core.client import LocalMemoryClient
from memrack_core.kernel.contracts import ContractError, ScopeKey, SearchRequest
from memrack_core.kernel.log import get_logger

from . import auth, dashboard, mcp, store_migrate, tools_api
from .jobs import JobService, build_job_service

__all__ = [
    "DAEMON_VERSION",
    "DEFAULT_HOST",
    "MAX_BODY_BYTES",
    "ROUTES",
    "ApiError",
    "AppContext",
    "DaemonApp",
    "Request",
    "Response",
    "Route",
    "create_app",
    "error_response",
    "openapi_spec",
]

_LOG = get_logger("daemon.app")

DAEMON_VERSION: str = memrack_core.__version__
DEFAULT_HOST: str = "127.0.0.1"
DEFAULT_PORT: int = 8765
MAX_BODY_BYTES: int = 1024 * 1024

SCOPE_HEADER_NAMES: dict[str, str] = {
    "profile": "x-memrack-profile",
    "client": "x-memrack-client",
    "session": "x-memrack-session",
    "agent": "x-memrack-agent",
}
HOME_HEADER: str = "x-memrack-home"
_SCOPE_BODY_FIELDS: tuple[str, ...] = ("profile", "client", "session", "agent")

_SEARCH_FIELDS = (
    "query",
    "mode",
    "backend",
    "limit",
    "scope",
    "hermes_home",
    "touch",
)
_WRITE_FIELDS = (
    "kind",
    "content",
    "tags",
    "backend",
    "session_id",
    "default_backend",
    "target_hint",
    "scope",
    "hermes_home",
)
_GET_FIELDS = ("target", "backend", "scope", "hermes_home")
_INGEST_FIELDS = (
    "source_ref",
    "text",
    "path",
    "chunk_chars",
    "chunk_overlap",
    "chunks_est",
    "scope",
    "hermes_home",
)


# ── value types ──────────────────────────────────────────────────────────────


@dataclass
class Request:
    """One decoded HTTP request (the transport builds it, dispatch consumes it)."""

    method: str
    path: str
    query: Mapping[str, str] = field(default_factory=dict)
    headers: Mapping[str, str] = field(default_factory=dict)
    body: bytes = b""
    peer: tuple[str, int] | None = None


@dataclass
class Response:
    """One HTTP response: a JSON body, or raw bytes with its own content type.

    `body` is the JSON payload (`None` -> JSON null); `raw_body` overrides it
    for non-JSON bodies (the dashboard HTML page, an empty `202`). An empty
    `content_type` sends no Content-Type header at all.
    """

    status: int
    body: Any
    headers: dict[str, str] = field(default_factory=dict)
    content_type: str = "application/json; charset=utf-8"
    raw_body: bytes | None = None

    def json_bytes(self) -> bytes:
        return json.dumps(
            self.body, ensure_ascii=False, allow_nan=False
        ).encode("utf-8")

    def body_bytes(self) -> bytes:
        if self.raw_body is not None:
            return self.raw_body
        return self.json_bytes()


class ApiError(Exception):
    """A typed REST error: HTTP status + honest `error`/`error_kind`."""

    def __init__(
        self,
        status: int,
        error: str,
        error_kind: str,
        *,
        headers: Mapping[str, str] | None = None,
    ) -> None:
        super().__init__(error)
        self.status = int(status)
        self.error = str(error)
        self.error_kind = str(error_kind)
        self.headers = dict(headers or {})


def error_response(
    status: int,
    error: str,
    error_kind: str,
    *,
    headers: Mapping[str, str] | None = None,
) -> Response:
    return Response(
        status, {"error": error, "error_kind": error_kind}, dict(headers or {})
    )


@dataclass(frozen=True)
class AppContext:
    """What handlers may touch: the client, the jobs, the daemon's own scope.

    `token` is the daemon bearer token — carried so the dashboard can scrub it
    from any status string; it is never embedded in a response body.
    """

    home: Path
    default_scope: ScopeKey
    client: Any
    jobs: JobService
    version: str = DAEMON_VERSION
    token: str = ""


@dataclass(frozen=True)
class Route:
    """One REST operation (route table + OpenAPI source).

    `raw_body`: the handler receives the undecoded bytes (`request.body`) and
    owns the parsing — `/mcp` reads one JSON-RPC message and answers a JSON-RPC
    error envelope for malformed input instead of the REST error shape.
    """

    method: str
    pattern: str
    name: str
    operation_id: str
    summary: str
    auth_required: bool
    handler: Callable[..., Response]
    request_schema: Mapping[str, Any] | None
    responses: Mapping[str, Any]
    raw_body: bool = False


# ── scope resolution ─────────────────────────────────────────────────────────


def _validate_fields(
    body: Mapping[str, Any], allowed: tuple[str, ...], *, what: str = "request body"
) -> None:
    unknown = sorted(set(body) - set(allowed))
    if unknown:
        raise ApiError(
            400,
            f"{what} has unexpected field(s): {', '.join(unknown)}",
            "invalid_request",
        )


def resolve_scope(
    ctx: AppContext, request: Request, body: Mapping[str, Any] | None = None
) -> ScopeKey:
    """Resolve the operation's ScopeKey: body scope > headers > daemon default."""
    payload = body if isinstance(body, Mapping) else {}
    resolved: dict[str, Any] = ctx.default_scope.as_dict()
    for field_name, header_name in SCOPE_HEADER_NAMES.items():
        value = request.headers.get(header_name)
        if value is not None:
            resolved[field_name] = value
    home_claim: Any = None
    if "hermes_home" in payload:
        home_claim = payload["hermes_home"]
    elif HOME_HEADER in request.headers:
        home_claim = request.headers.get(HOME_HEADER)
    raw_scope = payload.get("scope")
    if raw_scope is not None:
        if not isinstance(raw_scope, Mapping):
            raise ApiError(400, "scope must be a JSON object", "invalid_scope")
        unknown_scope = sorted(
            set(raw_scope) - set(_SCOPE_BODY_FIELDS) - {"hermes_home"}
        )
        if unknown_scope:
            raise ApiError(
                400,
                f"scope has unexpected field(s): {', '.join(unknown_scope)}",
                "invalid_scope",
            )
        for name in _SCOPE_BODY_FIELDS:
            if name in raw_scope:
                resolved[name] = raw_scope[name]
        if home_claim is None and "hermes_home" in raw_scope:
            home_claim = raw_scope["hermes_home"]
    if home_claim is not None:
        if not isinstance(home_claim, str) or not home_claim.strip():
            raise ApiError(
                400, "hermes_home must be a non-empty string", "invalid_scope"
            )
        claimed = Path(home_claim).expanduser().resolve()
        if claimed != ctx.home:
            raise ApiError(
                400,
                f"hermes_home {claimed} does not match this daemon's home {ctx.home}",
                "scope_mismatch",
            )
    try:
        return ScopeKey.from_dict(resolved)
    except ContractError as exc:
        raise ApiError(400, str(exc), "invalid_scope") from None


# ── handlers ─────────────────────────────────────────────────────────────────


def _handle_health(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    return Response(
        200, {"ok": True, "mode": "daemon", "version": ctx.version}
    )


def _handle_search(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    _validate_fields(body, _SEARCH_FIELDS)
    scope = resolve_scope(ctx, request, body)
    touch = body.get("touch", True)
    if not isinstance(touch, bool):
        raise ApiError(400, "touch must be a boolean", "invalid_request")
    payload = {
        key: value
        for key, value in body.items()
        if key not in ("touch", "scope", "hermes_home")
    }
    payload["scope"] = scope.as_dict()
    search_request = SearchRequest.from_dict(payload)
    answer = ctx.client.search(search_request, touch=touch)
    if not isinstance(answer, Mapping):
        raise ApiError(
            500, "client answered a non-object search answer", "internal_error"
        )
    return Response(200, dict(answer))


def _handle_write(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    _validate_fields(body, _WRITE_FIELDS)
    scope = resolve_scope(ctx, request, body)
    kind = body.get("kind")
    content = body.get("content")
    if not isinstance(kind, str) or not kind.strip():
        raise ApiError(
            400, "kind is required (explicit|curated)", "invalid_request"
        )
    if not isinstance(content, str):
        raise ApiError(400, "content is required (string)", "invalid_request")
    kwargs: dict[str, Any] = {}
    tags = body.get("tags")
    if tags is not None:
        if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
            raise ApiError(
                400, "tags must be a list of strings", "invalid_request"
            )
        kwargs["tags"] = list(tags)
    for name in ("backend", "default_backend", "target_hint"):
        if name in body and body[name] is not None:
            if not isinstance(body[name], str):
                raise ApiError(
                    400, f"{name} must be a string", "invalid_request"
                )
            kwargs[name] = body[name]
    if "session_id" in body and body["session_id"] is not None:
        if not isinstance(body["session_id"], str):
            raise ApiError(
                400, "session_id must be a string", "invalid_request"
            )
        kwargs["session_id"] = body["session_id"]
    elif scope.session:
        kwargs["session_id"] = scope.session
    result = ctx.client.write(kind.strip(), content, **kwargs)
    if not isinstance(result, Mapping):
        raise ApiError(
            500, "client answered a non-object write result", "internal_error"
        )
    out = dict(result)
    if out.get("error"):
        out.setdefault("error_kind", "write_failed")
        return Response(400, out)
    return Response(200, out)


def _handle_get(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    _validate_fields(body, _GET_FIELDS)
    resolve_scope(ctx, request, body)
    target = body.get("target")
    if not isinstance(target, str) or not target.strip():
        raise ApiError(400, "target is required (string)", "invalid_request")
    backend = body.get("backend")
    if backend is not None and not isinstance(backend, str):
        raise ApiError(400, "backend must be a string", "invalid_request")
    result = ctx.client.get(target.strip(), backend=backend)
    if result is None:
        return Response(200, None)
    if not isinstance(result, Mapping):
        raise ApiError(
            500, "client answered a non-object entry", "internal_error"
        )
    return Response(200, dict(result))


def _handle_status(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    resolve_scope(ctx, request, None)
    status = ctx.client.status()
    if not isinstance(status, Mapping):
        raise ApiError(
            500, "client answered a non-object status", "internal_error"
        )
    out = dict(status)
    out["mode"] = "daemon"
    out["ok"] = bool(status.get("ok", True))
    out["jobs"] = ctx.jobs.summary()
    return Response(200, out)


def _handle_ingest(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    _validate_fields(body, _INGEST_FIELDS)
    resolve_scope(ctx, request, body)
    source_ref = body.get("source_ref")
    if not isinstance(source_ref, str) or not source_ref.strip():
        raise ApiError(
            400, "source_ref is required (string)", "invalid_request"
        )
    text = body.get("text")
    path = body.get("path")
    if (text is None) == (path is None):
        raise ApiError(
            400, "exactly ONE of text/path is required", "invalid_request"
        )
    if text is not None and not isinstance(text, str):
        raise ApiError(400, "text must be a string", "invalid_request")
    if path is not None and not isinstance(path, str):
        raise ApiError(400, "path must be a string", "invalid_request")
    kwargs: dict[str, Any] = {}
    for name in ("chunk_chars", "chunk_overlap", "chunks_est"):
        if name in body and body[name] is not None:
            value = body[name]
            if isinstance(value, bool) or not isinstance(value, int) or value < 0:
                raise ApiError(
                    400, f"{name} must be a non-negative integer", "invalid_request"
                )
            kwargs[name] = value
    result = ctx.jobs.enqueue(source_ref.strip(), text=text, path=path, **kwargs)
    if result.get("error"):
        status = 503 if result.get("error_kind") == "ingest_unavailable" else 400
        return Response(status, dict(result))
    return Response(202, dict(result))


def _handle_job(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    resolve_scope(ctx, request, None)
    raw_id = str(params.get("id", ""))
    if not raw_id.isdigit():
        raise ApiError(
            400,
            f"invalid job id {raw_id!r} (expected a positive integer)",
            "invalid_request",
        )
    job_id = int(raw_id)
    if job_id < 1:
        raise ApiError(
            400,
            f"invalid job id {raw_id!r} (expected a positive integer)",
            "invalid_request",
        )
    job = ctx.jobs.job(job_id)
    if job is None:
        raise ApiError(404, f"unknown job {job_id}", "job_not_found")
    return Response(200, dict(job))


def _handle_openapi(
    ctx: AppContext, request: Request, body: Any, params: dict[str, str]
) -> Response:
    return Response(200, openapi_spec())


# ── OpenAPI: deterministic, generated from the route registry ────────────────

_SCOPE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "additionalProperties": False,
    "properties": {
        "profile": {"type": "string"},
        "client": {"type": "string"},
        "session": {"type": "string"},
        "agent": {"type": "string"},
        "hermes_home": {"type": "string"},
    },
}

_ERROR_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["error", "error_kind"],
    "properties": {
        "error": {"type": "string"},
        "error_kind": {"type": "string"},
    },
}

_SEARCH_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["query"],
    "additionalProperties": False,
    "properties": {
        "query": {"type": "string"},
        "mode": {"type": "string"},
        "backend": {"type": ["string", "null"]},
        "limit": {"type": "integer", "minimum": 1, "maximum": 32},
        "scope": {"$ref": "#/components/schemas/ScopeKey"},
        "hermes_home": {"type": "string"},
        "touch": {"type": "boolean"},
    },
}

_WRITE_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["kind", "content"],
    "additionalProperties": False,
    "properties": {
        "kind": {"type": "string", "enum": ["explicit", "curated"]},
        "content": {"type": "string"},
        "tags": {"type": ["array", "null"], "items": {"type": "string"}},
        "backend": {"type": ["string", "null"]},
        "session_id": {"type": "string"},
        "default_backend": {"type": ["string", "null"]},
        "target_hint": {"type": ["string", "null"]},
        "scope": {"$ref": "#/components/schemas/ScopeKey"},
        "hermes_home": {"type": "string"},
    },
}

_GET_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["target"],
    "additionalProperties": False,
    "properties": {
        "target": {"type": "string"},
        "backend": {"type": ["string", "null"]},
        "scope": {"$ref": "#/components/schemas/ScopeKey"},
        "hermes_home": {"type": "string"},
    },
}

_INGEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["source_ref"],
    "additionalProperties": False,
    "properties": {
        "source_ref": {"type": "string"},
        "text": {"type": ["string", "null"]},
        "path": {"type": ["string", "null"]},
        "chunk_chars": {"type": "integer", "minimum": 0},
        "chunk_overlap": {"type": "integer", "minimum": 0},
        "chunks_est": {"type": ["integer", "null"], "minimum": 0},
        "scope": {"$ref": "#/components/schemas/ScopeKey"},
        "hermes_home": {"type": "string"},
    },
}

_MCP_REQUEST_SCHEMA: dict[str, Any] = {
    "type": "object",
    "required": ["jsonrpc", "method"],
    "additionalProperties": True,
    "properties": {
        "jsonrpc": {"type": "string", "enum": ["2.0"]},
        "id": {"type": ["string", "integer", "null"]},
        "method": {"type": "string"},
        "params": {"type": "object"},
    },
}

_RESP_200 = {"description": "ok"}
_RESP_400 = {"description": "invalid request", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}}
_RESP_401 = {"description": "missing or invalid bearer token", "content": {"application/json": {"schema": {"$ref": "#/components/schemas/Error"}}}}


def _openapi_path(pattern: str) -> str:
    return pattern.replace("<", "{").replace(">", "}")


def openapi_spec() -> dict[str, Any]:
    """The deterministic OpenAPI 3 document generated from `ROUTES`."""
    paths: dict[str, dict[str, Any]] = {}
    for route in sorted(ROUTES, key=lambda r: (_openapi_path(r.pattern), r.method)):
        operation: dict[str, Any] = {
            "summary": route.summary,
            "operationId": route.operation_id,
            "responses": {str(code): value for code, value in route.responses.items()},
        }
        if route.auth_required:
            operation["security"] = [{"bearerAuth": []}]
        if route.request_schema is not None:
            operation["requestBody"] = {
                "required": True,
                "content": {"application/json": {"schema": route.request_schema}},
            }
        paths.setdefault(_openapi_path(route.pattern), {})[
            route.method.lower()
        ] = operation
    return {
        "openapi": "3.1.0",
        "info": {"title": "memrack daemon", "version": DAEMON_VERSION},
        "paths": {key: paths[key] for key in sorted(paths)},
        "components": {
            "schemas": {"Error": _ERROR_SCHEMA, "ScopeKey": _SCOPE_SCHEMA},
            "securitySchemes": {
                "bearerAuth": {"type": "http", "scheme": "bearer"}
            },
        },
    }


ROUTES: tuple[Route, ...] = (
    Route(
        "GET",
        "/health",
        "health",
        "health",
        "Loopback health probe (no auth)",
        False,
        _handle_health,
        None,
        {"200": _RESP_200},
    ),
    Route(
        "POST",
        "/v1/search",
        "search",
        "search",
        "Explicit search (SearchRequest -> SearchAnswer)",
        True,
        _handle_search,
        _SEARCH_SCHEMA,
        {"200": _RESP_200, "400": _RESP_400, "401": _RESP_401},
    ),
    Route(
        "POST",
        "/v1/write",
        "write",
        "write",
        "Write one atomic fact",
        True,
        _handle_write,
        _WRITE_SCHEMA,
        {"200": _RESP_200, "400": _RESP_400, "401": _RESP_401},
    ),
    Route(
        "POST",
        "/v1/get",
        "get",
        "get",
        "Resolve one target",
        True,
        _handle_get,
        _GET_SCHEMA,
        {"200": _RESP_200, "400": _RESP_400, "401": _RESP_401},
    ),
    Route(
        "GET",
        "/v1/status",
        "status",
        "status",
        "Rack status, telemetry snapshot and jobs summary",
        True,
        _handle_status,
        None,
        {"200": _RESP_200, "401": _RESP_401},
    ),
    Route(
        "POST",
        "/v1/ingest",
        "ingest",
        "ingest",
        "Enqueue one ingest source (async job)",
        True,
        _handle_ingest,
        _INGEST_SCHEMA,
        {"202": {"description": "job enqueued"}, "400": _RESP_400, "401": _RESP_401},
    ),
    Route(
        "GET",
        "/v1/jobs/<id>",
        "job",
        "job_status",
        "Ingest job state",
        True,
        _handle_job,
        None,
        {
            "200": _RESP_200,
            "400": _RESP_400,
            "401": _RESP_401,
            "404": {"description": "unknown job"},
        },
    ),
    Route(
        "GET",
        "/v1/tools",
        "tools",
        "tools",
        "The tool registry as JSON (name, description, schema)",
        True,
        tools_api.handle_tools,
        None,
        {"200": _RESP_200, "401": _RESP_401},
    ),
    Route(
        "POST",
        "/mcp",
        "mcp",
        "mcp",
        "MCP over JSON-RPC (initialize, tools/list, tools/call)",
        True,
        mcp.handle_mcp_request,
        _MCP_REQUEST_SCHEMA,
        {"200": _RESP_200, "400": _RESP_400, "401": _RESP_401},
        raw_body=True,
    ),
    Route(
        "GET",
        "/",
        "dashboard",
        "dashboard",
        "Read-only dashboard page (static shell, no data, no token)",
        False,
        dashboard.handle_index,
        None,
        {"200": {"description": "self-contained HTML page"}},
    ),
    Route(
        "GET",
        "/api/overview",
        "overview",
        "overview",
        "Dashboard overview: status, telemetry snapshot and queue summary",
        True,
        dashboard.handle_overview,
        None,
        {"200": _RESP_200, "401": _RESP_401},
    ),
    Route(
        "GET",
        "/openapi.json",
        "openapi",
        "openapi",
        "OpenAPI 3 document for the v1 routes",
        False,
        _handle_openapi,
        None,
        {"200": _RESP_200},
    ),
)


# ── dispatch ─────────────────────────────────────────────────────────────────


def _match_pattern(pattern: str, path: str) -> dict[str, str] | None:
    expected_parts = pattern.strip("/").split("/")
    actual_parts = path.strip("/").split("/")
    if len(expected_parts) != len(actual_parts):
        return None
    params: dict[str, str] = {}
    for expected, actual in zip(expected_parts, actual_parts):
        if expected.startswith("<") and expected.endswith(">"):
            if not actual:
                return None
            params[expected[1:-1]] = actual
        elif expected != actual:
            return None
    return params


class DaemonApp:
    """The daemon: store owner + REST server + ingest worker lifecycle."""

    def __init__(
        self,
        home: Any,
        *,
        config: Any = None,
        host: str = DEFAULT_HOST,
        port: int = DEFAULT_PORT,
        scope: ScopeKey | Mapping[str, Any] | None = None,
        client: Any = None,
        jobs: JobService | None = None,
        token: str | None = None,
        session_id: str = "",
        retry_delay: float = 2.0,
        idle_poll_s: float = 0.05,
        max_age_s: float | None = None,
        cleanup_on_start: bool = True,
    ) -> None:
        auth.require_loopback_host(host)
        self._host = host.strip().lower()
        self._requested_port = self._validate_port(port)
        store = store_migrate.ensure_store(home)
        self._store = store
        self._home = Path(store["home"])
        self._store_dir = Path(store["store_dir"])
        if token is None:
            self._token = auth.ensure_token(self._store_dir)
        else:
            candidate = token.strip() if isinstance(token, str) else ""
            if (
                not candidate
                or any(ch.isspace() for ch in candidate)
                or not candidate.isascii()
            ):
                raise ValueError(
                    "token must be a non-empty ASCII string without whitespace"
                )
            self._token = candidate
        if scope is None:
            self._default_scope = ScopeKey(profile="default", client="daemon")
        elif isinstance(scope, ScopeKey):
            self._default_scope = scope
        elif isinstance(scope, Mapping):
            self._default_scope = ScopeKey.from_dict(scope)
        else:
            raise TypeError("scope must be a ScopeKey or a mapping")
        self._client = client
        if self._client is None:
            local = LocalMemoryClient(session_id=session_id)
            self._client = local.initialize(self._home, config)
        if jobs is not None:
            self._jobs = jobs
        else:
            backends: Any = {}
            rack = getattr(self._client, "rack", None)
            if rack is not None:
                backends = getattr(rack, "backends", None) or {}
            job_options: dict[str, Any] = {
                "retry_delay": retry_delay,
                "idle_poll_s": idle_poll_s,
                "cleanup_on_start": cleanup_on_start,
            }
            if max_age_s is not None:
                job_options["max_age_s"] = max_age_s
            self._jobs = build_job_service(backends, **job_options)
        self._server: http.server.ThreadingHTTPServer | None = None
        self._thread: threading.Thread | None = None
        self._lock = threading.RLock()

    @staticmethod
    def _validate_port(port: Any) -> int:
        if isinstance(port, bool) or not isinstance(port, int):
            raise ValueError(f"invalid daemon port {port!r} (expected int)")
        if not (0 <= port <= 65535):
            raise ValueError(f"invalid daemon port {port!r} (expected 0..65535)")
        return port

    # ── properties ──

    @property
    def host(self) -> str:
        return self._host

    @property
    def port(self) -> int:
        server = self._server
        if server is not None:
            return int(server.server_address[1])
        return self._requested_port

    @property
    def url(self) -> str | None:
        if self._server is None:
            return None
        return f"http://{self._host}:{self.port}"

    @property
    def home(self) -> Path:
        return self._home

    @property
    def store_dir(self) -> Path:
        return self._store_dir

    @property
    def token(self) -> str:
        return self._token

    @property
    def default_scope(self) -> ScopeKey:
        return self._default_scope

    @property
    def client(self) -> Any:
        return self._client

    @property
    def jobs(self) -> JobService:
        return self._jobs

    def context(self) -> AppContext:
        return AppContext(
            home=self._home,
            default_scope=self._default_scope,
            client=self._client,
            jobs=self._jobs,
            version=DAEMON_VERSION,
            token=self._token,
        )

    # ── lifecycle ──

    def start(self) -> "DaemonApp":
        """Start the ingest worker and the loopback HTTP server (idempotent)."""
        with self._lock:
            if self._server is not None:
                return self
            self._jobs.start()
            handler_cls = type(
                "_BoundDaemonHandler",
                (_DaemonRequestHandler,),
                {"daemon_app": self},
            )
            server_cls = _DaemonHTTPServer
            if ":" in self._host:
                server_cls = type(
                    "_DaemonHTTPServerV6",
                    (_DaemonHTTPServer,),
                    {"address_family": socket.AF_INET6},
                )
            try:
                server = server_cls((self._host, self._requested_port), handler_cls)
            except BaseException:
                self._jobs.stop()
                raise
            self._server = server
            self._thread = threading.Thread(
                target=server.serve_forever,
                kwargs={"poll_interval": 0.02},
                name="memrack-daemon-http",
                daemon=True,
            )
            self._thread.start()
        return self

    def stop(self) -> None:
        """Stop HTTP server, worker and store (idempotent)."""
        with self._lock:
            server = self._server
            thread = self._thread
            self._server = None
            self._thread = None
        if server is not None:
            server.shutdown()
            server.server_close()
        if (
            thread is not None
            and thread.is_alive()
            and thread is not threading.current_thread()
        ):
            thread.join(timeout=5.0)
        self._jobs.stop()
        try:
            self._client.close()
        except Exception as exc:  # close failures are logged, never hidden
            _LOG.warning("daemon client close failed: %s: %s", type(exc).__name__, exc)

    def __enter__(self) -> "DaemonApp":
        return self.start()

    def __exit__(self, exc_type, exc, tb) -> bool:
        self.stop()
        return False

    # ── dispatch ──

    def dispatch(self, request: Request) -> Response:
        """Route one request -> Response; never raises (honest 4xx/5xx json)."""
        try:
            if request.peer is not None and not auth.is_loopback_peer(request.peer):
                raise ApiError(
                    403, "non-loopback peer refused", "forbidden"
                )
            method = str(request.method or "").upper()
            path = str(request.path or "/")
            matching = [
                (route, params)
                for route in ROUTES
                if (params := _match_pattern(route.pattern, path)) is not None
            ]
            if not matching:
                raise ApiError(404, f"no route for {path}", "not_found")
            allowed = sorted({route.method for route, _ in matching})
            if method not in allowed:
                raise ApiError(
                    405,
                    f"method {method} is not allowed for {path}",
                    "method_not_allowed",
                    headers={"Allow": ", ".join(allowed)},
                )
            route, params = next(
                (route, params) for route, params in matching if route.method == method
            )
            if route.auth_required and not auth.check_bearer(
                request.headers.get("authorization"), self._token
            ):
                raise ApiError(
                    401,
                    "missing or invalid bearer token",
                    "unauthorized",
                    headers={"WWW-Authenticate": "Bearer"},
                )
            if len(request.body) > MAX_BODY_BYTES:
                raise ApiError(
                    413,
                    f"request body exceeds {MAX_BODY_BYTES} bytes",
                    "payload_too_large",
                )
            body = None
            if method != "GET" and not route.raw_body:
                body = self._parse_body(request)
            elif route.raw_body:
                body = request.body
            return route.handler(self.context(), request, body, params)
        except ApiError as exc:
            return error_response(
                exc.status, exc.error, exc.error_kind, headers=exc.headers
            )
        except ContractError as exc:
            return error_response(400, str(exc), "invalid_request")
        except (ValueError, TypeError) as exc:
            return error_response(400, str(exc), "invalid_request")
        except Exception as exc:
            _LOG.error(
                "daemon internal error handling %s %s: %s: %s",
                request.method,
                request.path,
                type(exc).__name__,
                exc,
            )
            return error_response(
                500,
                f"internal error: {type(exc).__name__}: {exc}",
                "internal_error",
            )

    @staticmethod
    def _parse_body(request: Request) -> dict[str, Any]:
        raw = request.body or b""
        if not raw:
            raise ApiError(400, "request body required", "invalid_request")
        try:
            text = raw.decode("utf-8")
        except UnicodeDecodeError as exc:
            raise ApiError(
                400, f"request body is not valid UTF-8: {exc}", "invalid_json"
            ) from None
        try:
            data = json.loads(text)
        except ValueError as exc:
            raise ApiError(
                400, f"invalid JSON body: {exc}", "invalid_json"
            ) from None
        if not isinstance(data, dict):
            raise ApiError(
                400, "request body must be a JSON object", "invalid_request"
            )
        return data


def create_app(home: Any, *, start: bool = True, **kwargs: Any) -> DaemonApp:
    """Build a `DaemonApp` (started by default) for the store at `home`."""
    app = DaemonApp(home, **kwargs)
    if start:
        app.start()
    return app


# ── stdlib HTTP transport ────────────────────────────────────────────────────


class _DaemonHTTPServer(http.server.ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = True

    def handle_error(self, request, client_address) -> None:  # noqa: ARG002
        _LOG.debug("daemon http connection error from %s", client_address)


class _DaemonRequestHandler(http.server.BaseHTTPRequestHandler):
    server_version = "memrack-daemon"
    daemon_app: DaemonApp = None  # type: ignore[assignment]

    def log_message(self, format, *args) -> None:  # noqa: A002 - stdlib signature
        # Never log headers: the Authorization bearer token must not reach logs.
        _LOG.debug("daemon http: %s", format % args)

    def _handle(self) -> None:
        app = self.daemon_app
        parsed = urllib.parse.urlsplit(self.path)
        headers = {key.lower(): value for key, value in self.headers.items()}
        query: dict[str, str] = {}
        for key, values in urllib.parse.parse_qs(parsed.query).items():
            if values:
                query[key] = values[-1]
        body = b""
        response: Response | None = None
        length_header = self.headers.get("Content-Length")
        if length_header is not None:
            try:
                length = int(length_header)
            except (TypeError, ValueError):
                length = -1
            if length < 0:
                response = error_response(
                    400, "invalid Content-Length header", "invalid_request"
                )
            elif length > MAX_BODY_BYTES:
                response = error_response(
                    413,
                    f"request body exceeds {MAX_BODY_BYTES} bytes",
                    "payload_too_large",
                )
            elif length:
                body = self.rfile.read(length)
        if response is None:
            request = Request(
                method=self.command.upper(),
                path=parsed.path,
                query=query,
                headers=headers,
                body=body,
                peer=self.client_address,
            )
            response = app.dispatch(request)
        self._send(response)

    def _send(self, response: Response) -> None:
        payload = response.body_bytes()
        try:
            self.send_response(response.status)
            if response.content_type:
                self.send_header("Content-Type", response.content_type)
            self.send_header("Content-Length", str(len(payload)))
            for key, value in (response.headers or {}).items():
                self.send_header(key, value)
            self.end_headers()
            self.wfile.write(payload)
        except (BrokenPipeError, ConnectionResetError):
            return None

    def do_GET(self) -> None:  # noqa: N802 - stdlib naming
        self._handle()

    def do_POST(self) -> None:  # noqa: N802
        self._handle()

    def do_PUT(self) -> None:  # noqa: N802
        self._handle()

    def do_PATCH(self) -> None:  # noqa: N802
        self._handle()

    def do_DELETE(self) -> None:  # noqa: N802
        self._handle()
