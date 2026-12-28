"""tests/daemon/test_mcp.py — the MCP adapter: JSON-RPC tools over stdio and /mcp.

`daemon/mcp.py` speaks MCP (JSON-RPC 2.0) over two transports — line-delimited
stdio and the daemon's Streamable-HTTP endpoint `POST /mcp` — and dispatches
`tools/list` / `tools/call` through the ONE tool registry (8 built-ins +
mirrored provider tools under the shared name chain). Unknown tool names are
an honest MCP error (JSON-RPC -32602), never a guessed tool.
"""

import io
import json

import pytest

import memrack_core
from daemon import mcp, tools_api
from daemon.app import openapi_spec
from memrack_core.ltm.rack import Rack
from memrack_core.tools.registry import (
    BUILTIN_DESCRIPTIONS,
    BUILTIN_PARAMS,
    BUILTIN_TOOL_NAMES,
    builtin_registry,
)

from ._fakes import (
    MIRROR_PARAMS,
    MirrorBackend,
    RecordingClient,
    flat_schema,
    function_schema,
)
from ._http import daemon_app, http


def _rpc(method, msg_id=1, params=None):
    message = {"jsonrpc": "2.0", "id": msg_id, "method": method}
    if params is not None:
        message["params"] = params
    return message


def _call(registry, name, arguments=None, msg_id=7):
    params = {"name": name}
    if arguments is not None:
        params["arguments"] = arguments
    return mcp.handle_rpc(registry, _rpc("tools/call", msg_id, params))


def _registry(client=None):
    return tools_api.build_registry(client if client is not None else RecordingClient())


# ── initialize ───────────────────────────────────────────────────────────────


def test_initialize_negotiates_the_protocol_and_names_the_server():
    response = mcp.handle_rpc(
        _registry(),
        _rpc(
            "initialize",
            1,
            {
                "protocolVersion": "2025-06-18",
                "capabilities": {},
                "clientInfo": {"name": "test-client", "version": "0.1"},
            },
        ),
    )
    assert response["jsonrpc"] == "2.0"
    assert response["id"] == 1
    result = response["result"]
    assert result["protocolVersion"] == "2025-06-18"
    assert result["capabilities"] == {"tools": {"listChanged": False}}
    assert result["serverInfo"] == {
        "name": mcp.MCP_SERVER_NAME,
        "version": memrack_core.__version__,
    }


def test_initialize_falls_back_to_the_latest_protocol_for_unknown_versions():
    response = mcp.handle_rpc(
        _registry(), _rpc("initialize", 1, {"protocolVersion": "1999-01-01"})
    )
    assert response["result"]["protocolVersion"] == mcp.MCP_PROTOCOL_VERSION
    assert mcp.MCP_PROTOCOL_VERSION in mcp.SUPPORTED_PROTOCOL_VERSIONS


def test_initialize_without_params_uses_the_latest_protocol():
    response = mcp.handle_rpc(_registry(), _rpc("initialize", 1))
    assert response["result"]["protocolVersion"] == mcp.MCP_PROTOCOL_VERSION


def test_ping_answers_an_empty_result():
    response = mcp.handle_rpc(_registry(), _rpc("ping", 9))
    assert response == {"jsonrpc": "2.0", "id": 9, "result": {}}


# ── tools/list ───────────────────────────────────────────────────────────────


def test_tools_list_names_equal_the_registry():
    client = RecordingClient()
    registry = builtin_registry(client)
    response = mcp.handle_rpc(registry, _rpc("tools/list", 2))
    tools = response["result"]["tools"]
    assert [entry["name"] for entry in tools] == list(BUILTIN_TOOL_NAMES)
    assert sorted(entry["name"] for entry in tools) == registry.names()
    assert client.calls == [], "listing tools never calls the client"


def test_tools_list_entries_carry_the_mcp_input_schema_shape():
    response = mcp.handle_rpc(_registry(), _rpc("tools/list", 2))
    for entry in response["result"]["tools"]:
        name = entry["name"]
        assert set(entry) == {"name", "description", "inputSchema"}
        assert entry["description"] == BUILTIN_DESCRIPTIONS[name]
        assert entry["inputSchema"] == BUILTIN_PARAMS[name]


def test_tools_list_includes_mirrored_provider_tools_from_the_rack():
    backend = MirrorBackend(
        "demo",
        schemas=[
            function_schema("memrack__demo__ping", "ping the provider", MIRROR_PARAMS),
            flat_schema("memrack__demo__echo", "echo input"),
        ],
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    response = mcp.handle_rpc(_registry(client), _rpc("tools/list", 2))
    tools = response["result"]["tools"]
    assert [entry["name"] for entry in tools] == list(BUILTIN_TOOL_NAMES) + [
        "memrack__demo__ping",
        "memrack__demo__echo",
    ]
    ping = tools[8]
    assert ping["description"] == "ping the provider"
    assert ping["inputSchema"] == MIRROR_PARAMS
    assert backend.calls == []


# ── tools/call ───────────────────────────────────────────────────────────────


def test_tools_call_runs_the_real_search_handler_over_the_fake_client():
    client = RecordingClient()
    response = _call(
        _registry(client),
        "memrack_search",
        {"query": "relay", "mode": "fts"},
    )
    assert response["id"] == 7
    result = response["result"]
    assert result["isError"] is False
    assert result["content"][0]["type"] == "text"
    answer = json.loads(result["content"][0]["text"])
    assert answer["query"] == "relay"
    assert answer["results"][0]["content"] == "the relay listens on port 9000"
    kind, request, _kw = client.calls[0]
    assert kind == "search"
    assert request.query == "relay"
    assert request.mode == "fts"


def test_tools_call_runs_the_real_write_handler_over_the_fake_client():
    client = RecordingClient()
    response = _call(
        _registry(client),
        "memrack_write",
        {"kind": "explicit", "content": "the relay listens on port 9000"},
    )
    result = response["result"]
    assert result["isError"] is False
    answer = json.loads(result["content"][0]["text"])
    assert answer == {"status": "stored", "target": "fake:1"}
    kind, written_kind, content, _kw = client.calls[0]
    assert (kind, written_kind, content) == (
        "write",
        "explicit",
        "the relay listens on port 9000",
    )


def test_tools_call_flags_a_handler_error_answer_as_iserror():
    client = RecordingClient()
    response = _call(
        _registry(client),
        "memrack_write",
        {"kind": "bogus", "content": "the relay listens on port 9000"},
    )
    result = response["result"]
    assert result["isError"] is True
    answer = json.loads(result["content"][0]["text"])
    assert "not a write kind" in answer["error"]
    assert "hint" in answer
    assert client.calls == []


def test_tools_call_status_handler_answers_the_client_status():
    client = RecordingClient()
    response = _call(_registry(client), "memrack_status", {})
    result = response["result"]
    assert result["isError"] is False
    answer = json.loads(result["content"][0]["text"])
    assert answer["ok"] is True
    assert answer["rack"] == {"backends": [], "cards": {}, "counts": {}}
    assert client.calls == [("status",)]


def test_tools_call_mirrored_provider_tool_dispatches_to_the_backend():
    backend = MirrorBackend(
        "demo",
        schemas=[flat_schema("memrack__demo__ping", "ping")],
        answer={"pong": True},
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    response = _call(_registry(client), "memrack__demo__ping", {"q": "relay"})
    result = response["result"]
    assert result["isError"] is False
    assert json.loads(result["content"][0]["text"]) == {"pong": True}
    assert backend.calls == [("memrack__demo__ping", {"q": "relay"}, {})]


def test_tools_call_unknown_tool_is_an_honest_mcp_error():
    client = RecordingClient()
    response = _call(_registry(client), "memrack_does_not_exist", {})
    assert "result" not in response
    assert response["id"] == 7
    error = response["error"]
    assert error["code"] == mcp.INVALID_PARAMS
    assert error["data"]["error_kind"] == "unknown_tool"
    assert "memrack_does_not_exist" in error["message"]
    assert "memrack_search" in error["data"]["known"]
    assert client.calls == [], "an unknown tool never reaches the client"


def test_tools_call_without_a_name_or_with_non_object_arguments_is_invalid_params():
    client = RecordingClient()
    registry = _registry(client)
    bad_params = [
        {},
        {"name": 12},
        {"name": ""},
        {"name": "memrack_status", "arguments": ["not", "an", "object"]},
    ]
    for params in bad_params:
        response = mcp.handle_rpc(registry, _rpc("tools/call", 3, params))
        assert "result" not in response, params
        assert response["error"]["code"] == mcp.INVALID_PARAMS, params
        assert response["error"]["data"]["error_kind"] == "invalid_params", params
    assert client.calls == []


def test_tools_call_without_arguments_uses_an_empty_object():
    beat = RecordingClient()
    response = _call(_registry(beat), "memrack_status")
    assert response["result"]["isError"] is False
    assert [call[0] for call in beat.calls] == ["status"]


def test_handler_exception_is_flagged_as_an_error_result_not_a_crash():
    backend = MirrorBackend(
        "demo",
        schemas=[flat_schema("memrack__demo__boom", "boom")],
        error=RuntimeError("provider exploded"),
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    response = _call(_registry(client), "memrack__demo__boom", {})
    result = response["result"]
    assert result["isError"] is True
    answer = json.loads(result["content"][0]["text"])
    assert answer["error"] == "RuntimeError: provider exploded"
    assert answer["error_kind"] == "tool_failed"
    assert backend.calls == [("memrack__demo__boom", {}, {})]


# ── JSON-RPC envelope ────────────────────────────────────────────────────────


@pytest.mark.parametrize(
    "message",
    [
        {"jsonrpc": "2.0", "method": "notifications/initialized"},
        {"jsonrpc": "2.0", "method": "notifications/cancelled", "params": {}},
    ],
)
def test_notifications_are_answered_with_no_response(message):
    assert mcp.handle_rpc(_registry(), message) is None


def test_notification_method_with_an_id_is_invalid_request():
    response = mcp.handle_rpc(
        _registry(), {"jsonrpc": "2.0", "id": 8, "method": "notifications/initialized"}
    )
    assert response["id"] == 8
    assert response["error"]["code"] == mcp.INVALID_REQUEST
    assert "must not carry an id" in response["error"]["message"]


def test_unknown_method_is_method_not_found():
    response = mcp.handle_rpc(_registry(), _rpc("tools/unknown", 5))
    assert response["id"] == 5
    assert response["error"]["code"] == mcp.METHOD_NOT_FOUND
    assert "tools/unknown" in response["error"]["message"]


@pytest.mark.parametrize(
    "message",
    [
        {"id": 1, "method": "tools/list"},
        {"jsonrpc": "1.0", "id": 1, "method": "tools/list"},
        {"jsonrpc": "2.0", "id": 1},
        {"jsonrpc": "2.0", "id": 1, "method": 42},
        {"jsonrpc": "2.0", "id": 1, "method": "tools/list", "params": ["x"]},
    ],
)
def test_invalid_envelopes_are_invalid_request(message):
    response = mcp.handle_rpc(_registry(), message)
    assert response["error"]["code"] == mcp.INVALID_REQUEST
    assert response["jsonrpc"] == "2.0"


def test_batch_requests_are_refused_honestly():
    response = mcp.handle_rpc(
        _registry(),
        [_rpc("ping", 1), _rpc("ping", 2)],
    )
    assert response["error"]["code"] == mcp.INVALID_REQUEST
    assert "batch" in response["error"]["message"]


# ── Streamable HTTP: POST /mcp ───────────────────────────────────────────────


def test_http_mcp_endpoint_requires_a_bearer_token(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(
            f"{app.url}/mcp", method="POST", body=_rpc("initialize", 1, {})
        )
        assert status == 401
        assert payload["error_kind"] == "unauthorized"
        assert headers.get("www-authenticate") == "Bearer"
        assert app.token not in json.dumps(payload)
        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            body=_rpc("initialize", 1, {}),
            token="wrong-token",
        )
        assert status == 401
        assert payload["error_kind"] == "unauthorized"


def test_http_mcp_route_is_bearer_protected_in_openapi():
    operation = openapi_spec()["paths"]["/mcp"]["post"]
    assert operation["security"] == [{"bearerAuth": []}]


def test_http_mcp_initialize_and_tools_list_roundtrip(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body=_rpc(
                "initialize",
                1,
                {"protocolVersion": "2025-03-26", "capabilities": {}},
            ),
        )
        assert status == 200
        assert headers.get("content-type", "").startswith("application/json")
        assert payload["jsonrpc"] == "2.0"
        assert payload["id"] == 1
        assert payload["result"]["protocolVersion"] == "2025-03-26"
        assert payload["result"]["serverInfo"]["name"] == mcp.MCP_SERVER_NAME

        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body=_rpc("tools/list", 2),
        )
        assert status == 200
        assert [entry["name"] for entry in payload["result"]["tools"]] == list(
            BUILTIN_TOOL_NAMES
        )


def test_http_mcp_tools_call_writes_and_searches_through_the_daemon(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body=_rpc(
                "tools/call",
                3,
                {
                    "name": "memrack_write",
                    "arguments": {
                        "kind": "explicit",
                        "content": "the relay listens on port 9000",
                    },
                },
            ),
        )
        assert status == 200
        result = payload["result"]
        assert result["isError"] is False
        written = json.loads(result["content"][0]["text"])
        assert written["status"] == "stored"
        assert written["target"].startswith("base-db:")

        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body=_rpc(
                "tools/call",
                4,
                {
                    "name": "memrack_search",
                    "arguments": {"query": "relay", "mode": "fts"},
                },
            ),
        )
        assert status == 200
        answer = json.loads(payload["result"]["content"][0]["text"])
        assert answer["error"] is None
        assert [hit["content"] for hit in answer["results"]] == [
            "the relay listens on port 9000"
        ]


def test_http_mcp_unknown_tool_is_an_error_envelope_not_a_result(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body=_rpc(
                "tools/call", 5, {"name": "no_such_tool", "arguments": {}}
            ),
        )
        assert status == 200
        assert "result" not in payload
        assert payload["error"]["code"] == mcp.INVALID_PARAMS
        assert payload["error"]["data"]["error_kind"] == "unknown_tool"
        assert app.token not in json.dumps(payload)


def test_http_mcp_parse_error_is_400_with_a_jsonrpc_parse_error(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            raw_body=b"{not json",
        )
        assert status == 400
        assert payload["jsonrpc"] == "2.0"
        assert payload["id"] is None
        assert payload["error"]["code"] == mcp.PARSE_ERROR


def test_http_mcp_invalid_request_envelope_is_400(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body={"jsonrpc": "2.0", "id": 1},
        )
        assert status == 400
        assert payload["error"]["code"] == mcp.INVALID_REQUEST


def test_http_mcp_notification_is_202_with_an_empty_body(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(
            f"{app.url}/mcp",
            method="POST",
            token=app.token,
            body={"jsonrpc": "2.0", "method": "notifications/initialized"},
        )
        assert status == 202
        assert payload == ""
        assert headers.get("content-length") == "0"


def test_http_mcp_only_accepts_post(tmp_path):
    with daemon_app(tmp_path) as app:
        for method in ("GET", "DELETE"):
            status, payload, headers = http(
                f"{app.url}/mcp", method=method, token=app.token
            )
            assert status == 405, method
            assert payload["error_kind"] == "method_not_allowed"
            assert headers.get("allow") == "POST"


# ── stdio transport ──────────────────────────────────────────────────────────


def test_stdio_serves_requests_and_skips_notifications():
    client = RecordingClient()
    registry = _registry(client)
    lines = [
        json.dumps(_rpc("initialize", 1, {})),
        json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"}),
        json.dumps(_rpc("tools/list", 2)),
        json.dumps(
            _rpc("tools/call", 3, {"name": "memrack_status", "arguments": {}})
        ),
    ]
    stdout = io.StringIO()
    answered = mcp.serve_stdio(registry, stdin=io.StringIO("\n".join(lines) + "\n"), stdout=stdout)
    assert answered == 3
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2, 3]
    assert [entry["name"] for entry in responses[1]["result"]["tools"]] == list(
        BUILTIN_TOOL_NAMES
    )
    assert responses[2]["result"]["isError"] is False
    assert client.calls == [("status",)]


def test_stdio_parse_error_line_yields_an_error_and_keeps_serving():
    stdout = io.StringIO()
    stdin = io.StringIO(
        "definitely not json\n" + json.dumps(_rpc("ping", 4)) + "\n"
    )
    answered = mcp.serve_stdio(_registry(), stdin=stdin, stdout=stdout)
    assert answered == 2
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert responses[0]["id"] is None
    assert responses[0]["error"]["code"] == mcp.PARSE_ERROR
    assert responses[1] == {"jsonrpc": "2.0", "id": 4, "result": {}}


def test_stdio_ignores_blank_lines():
    stdout = io.StringIO()
    answered = mcp.serve_stdio(_registry(), stdin=io.StringIO("\n   \n\n"), stdout=stdout)
    assert answered == 0
    assert stdout.getvalue() == ""


# ── the stdio entry point: a real store over stdin/stdout ────────────────────


def test_stdio_main_serves_the_registry_of_a_real_store(tmp_path):
    stdin = io.StringIO(
        json.dumps(_rpc("initialize", 1, {}))
        + "\n"
        + json.dumps(_rpc("tools/list", 2))
        + "\n"
    )
    stdout = io.StringIO()
    code = mcp.stdio_main(["--home", str(tmp_path)], stdin=stdin, stdout=stdout)
    assert code == 0
    responses = [json.loads(line) for line in stdout.getvalue().splitlines()]
    assert [response["id"] for response in responses] == [1, 2]
    assert [entry["name"] for entry in responses[1]["result"]["tools"]] == list(
        BUILTIN_TOOL_NAMES
    )


def test_stdio_main_answers_an_unknown_tool_and_exits_cleanly(tmp_path):
    stdin = io.StringIO(
        json.dumps(_rpc("tools/call", 3, {"name": "nope", "arguments": {}})) + "\n"
    )
    stdout = io.StringIO()
    code = mcp.stdio_main(["--home", str(tmp_path)], stdin=stdin, stdout=stdout)
    assert code == 0
    response = json.loads(stdout.getvalue())
    assert response["id"] == 3
    assert response["error"]["code"] == mcp.INVALID_PARAMS
    assert response["error"]["data"]["error_kind"] == "unknown_tool"


# ── handle_body: the transport-neutral envelope mapping ──────────────────────


def test_handle_body_maps_request_notification_and_parse_error():
    registry = _registry()
    status, payload = mcp.handle_body(registry, json.dumps(_rpc("ping", 1)).encode())
    assert (status, payload["result"]) == (200, {})
    status, payload = mcp.handle_body(
        registry, json.dumps({"jsonrpc": "2.0", "method": "notifications/initialized"})
    )
    assert (status, payload) == (202, None)
    status, payload = mcp.handle_body(registry, b"")
    assert status == 400
    assert payload["error"]["code"] == mcp.INVALID_REQUEST
