"""mcp.py — MCP over JSON-RPC 2.0: stdio + Streamable HTTP (`/mcp`), tools only.

The daemon serves the ONE tool registry (`memrack_core.tools.registry`: the 8
built-ins plus the rack's mirrored provider tools under the shared 64-cap name
chain) over MCP as well as over REST — one service layer, two facades:

- `initialize`: negotiates the protocol version (a supported request version is
  echoed, anything else answers the latest supported one) and reports the
  server identity + the `tools` capability (`listChanged: false`);
- `tools/list`: every registry spec as `{"name", "description", "inputSchema"}`
  in registry order;
- `tools/call`: dispatches the registry handler by NAME and wraps its JSON
  answer as one text content block (`isError` when the answer carries an
  `error`); a handler exception is an `isError` tool result, never a crash;
- an unknown tool name is an honest MCP error — JSON-RPC `-32602` with
  `data.error_kind == "unknown_tool"` and the known names — nothing is guessed.

Transports:

- **stdio** (`serve_stdio` / `stdio_main`, runnable as `python -m daemon.mcp
  --home <store>`): one JSON-RPC message per line on stdin, one response line
  per request on stdout, notifications are silent;
- **Streamable HTTP** (`POST /mcp` in `daemon/app.py`): one JSON-RPC message
  per POST, JSON response for requests, `202 Accepted` with an empty body for
  notifications, `400` for a parse error / invalid envelope. Auth is the
  `/v1/*` law (loopback peer + bearer token); sessions are stateless (no
  `Mcp-Session-Id`, no server-initiated stream — a GET answers 405).

Import law: stdlib + `memrack_core` only; `daemon.app` types are imported
lazily inside the HTTP handler (the app imports this module at load time).
"""

from __future__ import annotations

import json
import sys
from collections.abc import Mapping
from typing import Any

import memrack_core

from .tools_api import build_registry

__all__ = [
    "INTERNAL_ERROR",
    "INVALID_PARAMS",
    "INVALID_REQUEST",
    "MCP_PROTOCOL_VERSION",
    "MCP_SERVER_NAME",
    "METHOD_NOT_FOUND",
    "PARSE_ERROR",
    "SUPPORTED_PROTOCOL_VERSIONS",
    "McpError",
    "handle_body",
    "handle_mcp_request",
    "handle_rpc",
    "initialize_result",
    "serve_stdio",
    "stdio_main",
    "tools_call_result",
    "tools_list_payload",
]

MCP_SERVER_NAME: str = "memrack-daemon"

# Newest first: the first entry is what an unknown/absent client version gets.
SUPPORTED_PROTOCOL_VERSIONS: tuple[str, ...] = (
    "2025-06-18",
    "2025-03-26",
    "2024-11-05",
)
MCP_PROTOCOL_VERSION: str = SUPPORTED_PROTOCOL_VERSIONS[0]

PARSE_ERROR: int = -32700
INVALID_REQUEST: int = -32600
METHOD_NOT_FOUND: int = -32601
INVALID_PARAMS: int = -32602
INTERNAL_ERROR: int = -32603

_INSTRUCTIONS = (
    "memrack daemon memory rack: the built-in search/write/status tools plus "
    "the docked providers' mirrored tools under the shared name chain."
)


class McpError(Exception):
    """A JSON-RPC error: numeric code, message and optional structured data."""

    def __init__(
        self,
        code: int,
        message: str,
        *,
        data: Mapping[str, Any] | None = None,
    ) -> None:
        super().__init__(message)
        self.code = int(code)
        self.message = str(message)
        self.data = dict(data) if data is not None else None

    def as_dict(self) -> dict[str, Any]:
        payload: dict[str, Any] = {"code": self.code, "message": self.message}
        if self.data:
            payload["data"] = self.data
        return payload


def _error_response(message_id: Any, exc: McpError) -> dict[str, Any]:
    return {"jsonrpc": "2.0", "id": message_id, "error": exc.as_dict()}


# ── MCP methods ──────────────────────────────────────────────────────────────


def initialize_result(params: Mapping[str, Any] | None = None) -> dict[str, Any]:
    """The `initialize` result: negotiated protocol version + server identity."""
    requested = params.get("protocolVersion") if isinstance(params, Mapping) else None
    version = (
        requested
        if requested in SUPPORTED_PROTOCOL_VERSIONS
        else MCP_PROTOCOL_VERSION
    )
    return {
        "protocolVersion": version,
        "capabilities": {"tools": {"listChanged": False}},
        "serverInfo": {"name": MCP_SERVER_NAME, "version": memrack_core.__version__},
        "instructions": _INSTRUCTIONS,
    }


def tools_list_payload(registry: Any) -> list[dict[str, Any]]:
    """Every registry spec in MCP shape (`inputSchema`), in registry order."""
    return [
        {
            "name": spec.name,
            "description": spec.description,
            "inputSchema": dict(spec.params_schema),
        }
        for spec in registry
    ]


def _answer_text(answer: Any) -> str:
    """The text block of one tool answer: a string as-is, JSON otherwise."""
    if isinstance(answer, str):
        return answer
    try:
        return json.dumps(answer, ensure_ascii=False, allow_nan=False, default=str)
    except (TypeError, ValueError):
        return json.dumps({"result": str(answer)}, ensure_ascii=False)


def tools_call_result(registry: Any, params: Any) -> dict[str, Any]:
    """The `tools/call` result: dispatch the registry handler by tool name."""
    if not isinstance(params, Mapping):
        raise McpError(
            INVALID_PARAMS,
            "tools/call params must be a JSON object",
            data={"error_kind": "invalid_params"},
        )
    name = params.get("name")
    if not isinstance(name, str) or not name.strip():
        raise McpError(
            INVALID_PARAMS,
            "tools/call needs a non-empty tool name",
            data={"error_kind": "invalid_params"},
        )
    arguments = params.get("arguments")
    if arguments is None:
        arguments = {}
    if not isinstance(arguments, Mapping):
        raise McpError(
            INVALID_PARAMS,
            "tools/call arguments must be a JSON object",
            data={"error_kind": "invalid_params"},
        )
    spec = registry.get(name)
    if spec is None:
        raise McpError(
            INVALID_PARAMS,
            f"unknown memrack tool {name!r} (nothing dispatched)",
            data={
                "error_kind": "unknown_tool",
                "name": name,
                "known": registry.names(),
            },
        )
    try:
        answer = spec.invoke(arguments)
    except Exception as exc:
        answer = {
            "error": f"{type(exc).__name__}: {exc}",
            "error_kind": "tool_failed",
        }
    is_error = isinstance(answer, Mapping) and bool(answer.get("error"))
    return {
        "content": [{"type": "text", "text": _answer_text(answer)}],
        "isError": bool(is_error),
    }


def _dispatch_method(
    registry: Any, method: str, params: Mapping[str, Any], *, notification: bool
) -> Any:
    if method == "initialize":
        return initialize_result(params)
    if method == "ping":
        return {}
    if method == "tools/list":
        return {"tools": tools_list_payload(registry)}
    if method == "tools/call":
        return tools_call_result(registry, params)
    if method.startswith("notifications/"):
        if notification:
            return None
        raise McpError(
            INVALID_REQUEST,
            f"notification method {method} must not carry an id",
        )
    raise McpError(METHOD_NOT_FOUND, f"method not found: {method}")


# ── JSON-RPC envelope ────────────────────────────────────────────────────────


def handle_rpc(registry: Any, message: Any) -> dict[str, Any] | None:
    """One parsed JSON-RPC message -> one response, or None for a notification.

    Never raises: envelope faults answer a JSON-RPC error (-32700/-32600), an
    unknown method -32601, bad tool parameters -32602 and an unexpected
    failure -32603. A notification (no `id`) is always silent.
    """
    if isinstance(message, list):
        return _error_response(
            None,
            McpError(
                INVALID_REQUEST,
                "batch requests are not supported (one JSON-RPC message per request)",
            ),
        )
    message_id = message.get("id") if isinstance(message, Mapping) else None
    notification = isinstance(message, Mapping) and "id" not in message
    try:
        if not isinstance(message, Mapping):
            raise McpError(INVALID_REQUEST, "a JSON-RPC message must be an object")
        if message.get("jsonrpc") != "2.0":
            raise McpError(INVALID_REQUEST, 'jsonrpc must be "2.0"')
        method = message.get("method")
        if not isinstance(method, str) or not method.strip():
            raise McpError(INVALID_REQUEST, "method must be a non-empty string")
        params = message.get("params")
        if params is not None and not isinstance(params, Mapping):
            raise McpError(INVALID_REQUEST, "params must be a JSON object")
        result = _dispatch_method(
            registry,
            method,
            params if isinstance(params, Mapping) else {},
            notification=notification,
        )
    except McpError as exc:
        if notification:
            return None
        return _error_response(message_id, exc)
    except Exception as exc:
        if notification:
            return None
        return _error_response(
            message_id,
            McpError(INTERNAL_ERROR, f"internal error: {type(exc).__name__}: {exc}"),
        )
    if notification or result is None:
        return None
    return {"jsonrpc": "2.0", "id": message_id, "result": result}


def handle_body(
    registry: Any, raw: Any
) -> tuple[int, dict[str, Any] | None]:
    """One raw HTTP request body -> (http status, JSON-RPC response or None).

    `400` for malformed JSON (-32700) or an invalid envelope (-32600), `202`
    with no body for a notification, `200` for every request response.
    """
    if raw is None:
        raw = b""
    if isinstance(raw, (bytes, bytearray)):
        try:
            text = bytes(raw).decode("utf-8")
        except UnicodeDecodeError as exc:
            return 400, _error_response(
                None, McpError(PARSE_ERROR, f"request body is not valid UTF-8: {exc}")
            )
    elif isinstance(raw, str):
        text = raw
    else:
        return 400, _error_response(
            None, McpError(INVALID_REQUEST, "request body must be JSON text")
        )
    if not text.strip():
        return 400, _error_response(
            None, McpError(INVALID_REQUEST, "request body required (one JSON-RPC message)")
        )
    try:
        message = json.loads(text)
    except ValueError as exc:
        return 400, _error_response(None, McpError(PARSE_ERROR, f"parse error: {exc}"))
    if isinstance(message, list):
        return 400, _error_response(
            None,
            McpError(
                INVALID_REQUEST,
                "batch requests are not supported (one JSON-RPC message per request)",
            ),
        )
    response = handle_rpc(registry, message)
    if response is None:
        return 202, None
    if (
        "error" in response
        and response["error"].get("code") == INVALID_REQUEST
    ):
        return 400, response
    return 200, response


# ── transports ───────────────────────────────────────────────────────────────


def serve_stdio(registry: Any, *, stdin: Any = None, stdout: Any = None) -> int:
    """Line-delimited JSON-RPC on stdin/stdout; returns the responses written."""
    source = stdin if stdin is not None else sys.stdin
    sink = stdout if stdout is not None else sys.stdout
    answered = 0
    for line in source:
        text = str(line).strip()
        if not text:
            continue
        try:
            message = json.loads(text)
        except ValueError as exc:
            response: dict[str, Any] | None = _error_response(
                None, McpError(PARSE_ERROR, f"parse error: {exc}")
            )
        else:
            response = handle_rpc(registry, message)
        if response is None:
            continue
        sink.write(json.dumps(response, ensure_ascii=False) + "\n")
        sink.flush()
        answered += 1
    return answered


def handle_mcp_request(ctx: Any, request: Any, body: Any = None, params: Any = None) -> Any:
    """`POST /mcp` handler: one JSON-RPC message in, one JSON response out."""
    from daemon.app import Response

    registry = build_registry(ctx.client, hermes_home=ctx.home)
    status, payload = handle_body(registry, request.body)
    if payload is None:
        return Response(status, None, content_type="", raw_body=b"")
    return Response(status, payload)


def stdio_main(argv: Any = None, *, stdin: Any = None, stdout: Any = None) -> int:
    """Run the stdio MCP server against ONE store home (embedded client).

    `--home` names the store home (default: the kernel's default hermes home).
    The store is opened like the daemon opens it (`store_migrate.ensure_store`
    stamps/verifies the schema marker) and the registry is the daemon's: the 8
    built-ins over a `LocalMemoryClient` plus the rack's mirrored provider
    tools. One JSON-RPC message per line on stdin, one response line per
    request on stdout; notifications stay silent. Returns the process exit
    code (0 after a clean EOF).
    """
    import argparse
    from pathlib import Path

    from memrack_core.client import LocalMemoryClient
    from memrack_core.kernel import paths as kernel_paths

    from . import store_migrate

    parser = argparse.ArgumentParser(
        prog="memrack-mcp",
        description="memrack stdio MCP server (initialize, tools/list, tools/call)",
    )
    parser.add_argument(
        "--home",
        default=None,
        help="store home (default: the kernel's hermes home)",
    )
    args = parser.parse_args(argv)
    home = (
        Path(args.home).expanduser()
        if args.home
        else kernel_paths.default_hermes_home()
    )
    store = store_migrate.ensure_store(home)
    store_home = Path(store["home"])
    client = LocalMemoryClient().initialize(store_home)
    try:
        registry = build_registry(client, hermes_home=store_home)
        serve_stdio(registry, stdin=stdin, stdout=stdout)
        return 0
    finally:
        client.close()


if __name__ == "__main__":  # pragma: no cover - process entry point
    raise SystemExit(stdio_main())
