"""tests/daemon/test_tools_api.py — `GET /v1/tools` and the daemon tool registry.

`GET /v1/tools` answers the same `ToolSpec`s the Hermes adapter and the MCP
adapter serve: the 8 built-ins plus the docked providers' mirrored tools under
the shared 64-cap name chain. Read-only, bearer-protected like every `/v1/*`
operation.
"""

import json

import pytest

from daemon import tools_api
from daemon.app import openapi_spec
from memrack_core.ltm.rack import Rack
from memrack_core.tools.namechain import MirrorNameError
from memrack_core.tools.registry import (
    BUILTIN_DESCRIPTIONS,
    BUILTIN_PARAMS,
    BUILTIN_TOOL_NAMES,
    ToolSpec,
    builtin_registry,
)

from ._fakes import (
    MIRROR_PARAMS,
    MirrorBackend,
    PlainRackBackend,
    RecordingClient,
    flat_schema,
    function_schema,
)
from ._http import daemon_app, http


# ── the REST surface ─────────────────────────────────────────────────────────


def test_v1_tools_requires_a_bearer_token(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(f"{app.url}/v1/tools")
        assert status == 401
        assert payload["error_kind"] == "unauthorized"
        assert headers.get("www-authenticate") == "Bearer"
        assert app.token not in json.dumps(payload)
        status, payload, _ = http(f"{app.url}/v1/tools", token="wrong-token")
        assert status == 401
        assert payload["error_kind"] == "unauthorized"


def test_v1_tools_lists_the_eight_builtins_in_order(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(f"{app.url}/v1/tools", token=app.token)
        assert status == 200
        assert payload["count"] == 8
        assert [entry["name"] for entry in payload["tools"]] == list(
            BUILTIN_TOOL_NAMES
        )


def test_v1_tools_descriptions_and_schemas_match_the_registry(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(f"{app.url}/v1/tools", token=app.token)
        assert status == 200
        for entry in payload["tools"]:
            name = entry["name"]
            assert set(entry) == {"name", "description", "schema"}
            assert entry["description"] == BUILTIN_DESCRIPTIONS[name]
            assert entry["schema"] == BUILTIN_PARAMS[name]


def test_v1_tools_payload_equals_the_registry_payload_helper(tmp_path):
    fake = RecordingClient()
    with daemon_app(tmp_path, client=fake) as app:
        status, payload, _ = http(f"{app.url}/v1/tools", token=app.token)
        assert status == 200
        assert payload == tools_api.tools_payload(builtin_registry(fake))
        assert "memrack_status" in [entry["name"] for entry in payload["tools"]]


def test_v1_tools_is_read_only(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(
            f"{app.url}/v1/tools", method="POST", token=app.token, body={}
        )
        assert status == 405
        assert payload["error_kind"] == "method_not_allowed"
        assert headers.get("allow") == "GET"


def test_v1_tools_route_is_bearer_protected_in_openapi():
    operation = openapi_spec()["paths"]["/v1/tools"]["get"]
    assert operation["security"] == [{"bearerAuth": []}]


# ── the registry: built-ins + mirrored provider tools ────────────────────────


def test_build_registry_with_a_rackless_client_serves_builtins_only():
    registry = tools_api.build_registry(RecordingClient())
    assert registry.names() == sorted(BUILTIN_TOOL_NAMES)


def test_mirrored_tool_specs_skip_backends_without_the_mirror_surface():
    client = RecordingClient(rack=Rack({"plain": PlainRackBackend()}))
    assert tools_api.mirrored_tool_specs(client) == []
    assert tools_api.mirrored_tool_specs(RecordingClient()) == []


def test_mirrored_tool_specs_read_both_schema_shapes():
    backend = MirrorBackend(
        "demo",
        schemas=[
            function_schema("memrack__demo__ping", "ping the provider", MIRROR_PARAMS),
            flat_schema("memrack__demo__echo", "echo input"),
        ],
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    specs = tools_api.mirrored_tool_specs(client)
    assert [spec.name for spec in specs] == [
        "memrack__demo__ping",
        "memrack__demo__echo",
    ]
    assert [spec.description for spec in specs] == [
        "ping the provider",
        "echo input",
    ]
    assert specs[0].params_schema == MIRROR_PARAMS
    assert specs[1].params_schema == {"type": "object", "properties": {}}
    assert all(isinstance(spec, ToolSpec) for spec in specs)


def test_mirrored_tool_schema_without_a_name_is_dropped():
    backend = MirrorBackend(
        "demo",
        schemas=[
            {"description": "nameless", "parameters": {"type": "object"}},
            flat_schema("memrack__demo__echo", "echo input"),
        ],
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    assert [spec.name for spec in tools_api.mirrored_tool_specs(client)] == [
        "memrack__demo__echo"
    ]


def test_v1_tools_includes_mirrored_provider_tools_under_the_namechain(tmp_path):
    backend = MirrorBackend(
        "demo",
        schemas=[
            function_schema("memrack__demo__ping", "ping the provider", MIRROR_PARAMS),
            flat_schema("memrack__demo__echo", "echo input"),
        ],
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    with daemon_app(tmp_path, client=client) as app:
        status, payload, _ = http(f"{app.url}/v1/tools", token=app.token)
        assert status == 200
        names = [entry["name"] for entry in payload["tools"]]
        assert names[:8] == list(BUILTIN_TOOL_NAMES)
        assert names[8:] == ["memrack__demo__ping", "memrack__demo__echo"]
        assert payload["count"] == len(names) == 10
        ping = payload["tools"][8]
        assert ping["description"] == "ping the provider"
        assert ping["schema"] == MIRROR_PARAMS


def test_mirrored_tool_collision_fails_closed():
    first = MirrorBackend(
        "demo", schemas=[flat_schema("memrack__demo__ping", "ping")]
    )
    second = MirrorBackend(
        "demo", schemas=[flat_schema("memrack__demo__ping", "ping again")]
    )
    client = RecordingClient(rack=Rack({"a": first, "b": second}))
    with pytest.raises(MirrorNameError):
        tools_api.build_registry(client)
    with pytest.raises(MirrorNameError):
        tools_api.mirrored_tool_specs(client)


def test_mirrored_tool_schema_failure_is_not_hidden():
    class _BrokenMirror(MirrorBackend):
        def tool_schemas(self):
            raise RuntimeError("provider schema list exploded")

    client = RecordingClient(rack=Rack({"demo": _BrokenMirror("demo")}))
    with pytest.raises(RuntimeError, match="schema list exploded"):
        tools_api.mirrored_tool_specs(client)


def test_mirrored_tool_dispatch_calls_the_provider_with_the_effective_name():
    backend = MirrorBackend(
        "demo", schemas=[flat_schema("memrack__demo__ping", "ping")]
    )
    client = RecordingClient(rack=Rack({"demo": backend}))
    registry = tools_api.build_registry(client)
    out = registry.dispatch("memrack__demo__ping", {"q": "relay"})
    assert backend.calls == [("memrack__demo__ping", {"q": "relay"}, {})]
    assert out == {"tool": "memrack__demo__ping", "args": {"q": "relay"}}


# ── the plain JSON payload ───────────────────────────────────────────────────


def test_tool_spec_payload_is_plain_json_without_the_handler():
    spec = ToolSpec(
        "memrack__demo__ping",
        "ping the provider",
        {"type": "object", "properties": {"q": {"type": "string"}}},
        lambda args: {"ok": True},
    )
    entry = tools_api.tool_spec_payload(spec)
    assert set(entry) == {"name", "description", "schema"}
    assert entry["name"] == "memrack__demo__ping"
    assert entry["description"] == "ping the provider"
    assert entry["schema"] == spec.params_schema
    assert json.loads(json.dumps(entry)) == entry
    entry["schema"]["mutated"] = True
    assert "mutated" not in spec.params_schema, "the payload carries a copy"


def test_tools_payload_counts_and_json_dumps_cleanly():
    registry = builtin_registry(RecordingClient())
    payload = tools_api.tools_payload(registry)
    assert payload["count"] == len(payload["tools"]) == 8
    assert json.loads(json.dumps(payload)) == payload
