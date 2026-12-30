"""tests/core/tools/test_registry.py — ToolSpec, the 8 built-ins, ToolRegistry.

The registry is the ONE tool surface: Hermes (function-calling schemas), the
daemon (REST `/v1/tools`, MCP) and the catalog proxy read the same specs. The
handlers are thin over the client and the LTM/WM APIs, and every answer keeps
the field names of the old provider surface.
"""

import ast
import json
import subprocess
import sys
from dataclasses import FrozenInstanceError
from pathlib import Path

import pytest

import memrack_core
from memrack_core.kernel.contracts import SearchRequest
from memrack_core.tools import mirror, registry
from memrack_core.tools.registry import (
    BUILTIN_TOOL_NAMES,
    ToolRegistry,
    ToolSpec,
    UnknownToolError,
    builtin_registry,
    builtin_tool_specs,
    review_card,
    schemas,
)
from memrack_core.wm.ops import WmOps

_PKG = Path(memrack_core.__file__).resolve().parent
_TOOLS_DIR = _PKG / "tools"
_REPO = _PKG.parent

_BUILTIN_NAMES = [
    "memrack_search",
    "memrack_write",
    "memrack_status",
    "memrack_import",
    "memrack_dock",
    "memrack_vec_add",
    "memrack_buffer_read",
    "memrack_card_review",
]


class FakeClient:
    """Duck-typed MemoryClient: records every call, answers canned data."""

    def __init__(self, *, search_answer=None, write_answer=None, status=None, rack=None):
        self.calls = []
        self._search_answer = search_answer or {"query": "", "results": []}
        self._write_answer = write_answer or {"status": "stored", "id": 1}
        self._status = status or {"ok": True, "mode": "embedded"}
        self._rack = rack

    @property
    def rack(self):
        return self._rack

    def search(self, req):
        self.calls.append(("search", req))
        return dict(self._search_answer)

    def write(self, kind, content, **kw):
        self.calls.append(("write", kind, content, kw))
        if callable(self._write_answer):
            return self._write_answer(kind, content, kw)
        return dict(self._write_answer)

    def status(self):
        self.calls.append(("status",))
        return dict(self._status)


class FakeWmClient(FakeClient):
    """A client that owns session WM ops (the embedded client's shape)."""

    def __init__(self, *, wm, **kw):
        super().__init__(**kw)
        self._wm = wm

    def wm(self, session_id=""):
        self.calls.append(("wm", session_id))
        return self._wm


def _specs(client=None, **kw):
    return builtin_tool_specs(client if client is not None else FakeClient(), **kw)


def _dispatch(client, name, args=None, **kw):
    reg = builtin_registry(client, **kw)
    return reg.dispatch(name, args or {})


# ── specs + schemas ──────────────────────────────────────────────────────────


def test_builtin_specs_are_the_eight_tools():
    assert BUILTIN_TOOL_NAMES == tuple(_BUILTIN_NAMES)
    specs = _specs()
    assert isinstance(specs, list)
    assert [spec.name for spec in specs] == _BUILTIN_NAMES
    assert all(isinstance(spec, ToolSpec) for spec in specs)
    assert all(spec.description for spec in specs)
    assert all(isinstance(spec.params_schema, dict) for spec in specs)
    assert all(callable(spec.handler) for spec in specs)


def test_builtin_schemas_are_function_calling_shapes():
    reg = builtin_registry(FakeClient())
    out = reg.schemas()
    assert len(out) == 8
    for schema, name in zip(out, _BUILTIN_NAMES):
        assert schema["type"] == "function"
        function = schema["function"]
        assert function["name"] == name
        assert function["description"]
        assert isinstance(function["parameters"], dict)
        assert function["parameters"]["type"] == "object"
    assert {schema["function"]["name"] for schema in out} == set(_BUILTIN_NAMES)


def test_search_schema_contract_is_unchanged():
    params = registry.BUILTIN_PARAMS["memrack_search"]
    assert params == {
        "type": "object",
        "properties": {
            "query": {"type": "string"},
            "mode": {
                "type": "string",
                "enum": ["fts", "vec", "pointers", "episodic", "all"],
                "default": "all",
            },
            "backend": {"type": "string"},
            "limit": {"type": "integer", "default": 8},
        },
        "required": ["query"],
        "additionalProperties": False,
    }


def test_write_schema_contract_is_unchanged():
    params = registry.BUILTIN_PARAMS["memrack_write"]
    assert params == {
        "type": "object",
        "properties": {
            "content": {"type": "string"},
            "backend": {"type": "string"},
            "kind": {"type": "string", "enum": ["explicit", "curated"], "default": "explicit"},
            "tags": {"type": "array", "items": {"type": "string"}},
        },
        "required": ["content"],
        "additionalProperties": False,
    }


def test_status_and_import_schemas_are_unchanged():
    assert registry.BUILTIN_PARAMS["memrack_status"] == {
        "type": "object",
        "properties": {},
        "required": [],
        "additionalProperties": False,
    }
    assert registry.BUILTIN_PARAMS["memrack_import"] == {
        "type": "object",
        "properties": {
            "source": {
                "type": "string",
                "enum": ["memory", "user", "both"],
                "default": "both",
            }
        },
        "required": [],
        "additionalProperties": False,
    }


def test_dock_and_buffer_schemas_are_unchanged():
    assert registry.BUILTIN_PARAMS["memrack_dock"] == {
        "type": "object",
        "properties": {
            "action": {
                "type": "string",
                "enum": ["list", "offer", "show", "probe", "refresh", "remove"],
                "default": "list",
            },
            "provider": {"type": "string"},
        },
        "required": [],
        "additionalProperties": False,
    }
    assert registry.BUILTIN_PARAMS["memrack_buffer_read"] == {
        "type": "object",
        "properties": {"limit": {"type": "integer", "default": 12}},
        "required": [],
        "additionalProperties": False,
    }


def test_vec_add_and_card_review_schemas_are_unchanged():
    vec = registry.BUILTIN_PARAMS["memrack_vec_add"]
    assert vec["required"] == ["source_ref"]
    assert vec["additionalProperties"] is False
    assert set(vec["properties"]) == {
        "source_ref",
        "text",
        "path",
        "chunk_chars",
        "chunk_overlap",
        "pages",
    }
    assert vec["properties"]["chunk_chars"] == {"type": "integer", "default": 1200}
    assert vec["properties"]["chunk_overlap"] == {"type": "integer", "default": 0}
    review = registry.BUILTIN_PARAMS["memrack_card_review"]
    assert review["required"] == ["backend", "best_for", "limits"]
    assert set(review["properties"]) == {"backend", "best_for", "limits"}
    assert review["additionalProperties"] is False


def test_schemas_helper_accepts_specs_and_a_registry():
    specs = _specs()
    assert schemas(specs) == ToolRegistry(specs).schemas()
    one = ToolSpec("t", "d", {"type": "object"}, lambda args: None)
    assert schemas([one]) == [
        {
            "type": "function",
            "function": {"name": "t", "description": "d", "parameters": {"type": "object"}},
        }
    ]
    assert schemas(one) == schemas([one])


# ── ToolSpec + ToolRegistry ──────────────────────────────────────────────────


def test_tool_spec_is_frozen_with_the_documented_field_order():
    calls = []
    spec = ToolSpec("memrack_x", "does x", {"type": "object"}, lambda args: calls.append(args))
    assert spec.name == "memrack_x"
    assert spec.description == "does x"
    assert spec.params_schema == {"type": "object"}
    assert spec.invoke({"a": 1}) is None
    assert calls == [{"a": 1}], "invoke hands the handler a plain dict"
    with pytest.raises(FrozenInstanceError):
        spec.name = "renamed"
    with pytest.raises(ValueError):
        ToolSpec("", "d", {}, lambda args: None)


def test_tool_spec_render_is_json_text():
    spec = ToolSpec("t", "d", {"type": "object"}, lambda args: {"note": "größe", "n": 1})
    text = spec.render({"x": 1})
    assert json.loads(text) == {"note": "größe", "n": 1}
    assert "größe" in text, "render keeps unicode (ensure_ascii=False)"


def test_registry_dispatch_unknown_tool_is_an_honest_error():
    reg = builtin_registry(FakeClient())
    assert reg.get("memrack_nope") is None
    assert "memrack_nope" not in reg
    assert "memrack_search" in reg
    assert reg.names() == sorted(_BUILTIN_NAMES)
    assert len(reg) == 8
    assert issubclass(UnknownToolError, KeyError)
    with pytest.raises(UnknownToolError) as excinfo:
        reg.dispatch("memrack_nope", {})
    message = str(excinfo.value)
    assert "memrack_nope" in message
    assert "memrack_search" in message, "the error names what IS dispatchable"


def test_registry_rejects_duplicate_registration_and_non_specs():
    reg = ToolRegistry()
    spec = ToolSpec("dup", "d", {}, lambda args: None)
    reg.register(spec)
    with pytest.raises(ValueError):
        reg.register(ToolSpec("dup", "other", {}, lambda args: None))
    with pytest.raises(TypeError):
        reg.register("not-a-spec")
    assert reg.get("dup") is spec
    assert reg.dispatch("dup") is None, "dispatch without args passes an empty dict"


# ── memrack_search ───────────────────────────────────────────────────────────


def test_search_handler_delegates_to_client_search():
    client = FakeClient(search_answer={"query": "relay", "results": [{"content": "x"}]})
    answer = _dispatch(
        client,
        "memrack_search",
        {"query": "  relay  ", "mode": "vec", "backend": "vec", "limit": 5},
    )
    assert answer == {"query": "relay", "results": [{"content": "x"}]}
    (call,) = client.calls
    assert call[0] == "search"
    request = call[1]
    assert isinstance(request, SearchRequest)
    assert request.query == "relay"
    assert request.mode == "vec"
    assert request.backend == "vec"
    assert request.limit == 5


def test_search_handler_defaults_mode_all_and_default_limit():
    client = FakeClient()
    _dispatch(client, "memrack_search", {"query": "relay"})
    request = client.calls[0][1]
    assert request.mode == "all"
    assert request.backend is None
    assert request.limit == 8


def test_search_handler_rejects_bad_limit_without_calling_client():
    client = FakeClient()
    out = _dispatch(client, "memrack_search", {"query": "relay", "limit": "many"})
    assert out["error"] == "limit must be an integer (1-32)"
    assert out["error_kind"] == "invalid_request"
    assert "8" in out["hint"], "the hint names the default limit"
    assert out["error_kind"] == "invalid_request"
    assert client.calls == []


def test_search_handler_rejects_bad_mode_without_calling_client():
    client = FakeClient()
    out = _dispatch(client, "memrack_search", {"query": "relay", "mode": "bad mode!"})
    assert "error" in out
    assert out["error_kind"] == "invalid_request"
    assert client.calls == []


# ── memrack_write ────────────────────────────────────────────────────────────


def test_write_handler_delegates_to_client_write():
    client = FakeClient(write_answer={"status": "stored", "id": 7, "target": "t"})
    out = _dispatch(
        client,
        "memrack_write",
        {"content": "  one fact  ", "kind": "curated", "backend": "base-db", "tags": ["a", "b"]},
        session_id="S1",
    )
    assert out == {"status": "stored", "id": 7, "target": "t"}
    assert client.calls == [
        (
            "write",
            "curated",
            "one fact",
            {"backend": "base-db", "tags": ["a", "b"], "session_id": "S1"},
        )
    ]


def test_write_handler_normalizes_the_legacy_curation_kind():
    client = FakeClient()
    _dispatch(client, "memrack_write", {"content": "one fact", "kind": "curation"})
    assert client.calls[0][1] == "curated"


def test_write_handler_defaults_to_explicit_without_tags():
    client = FakeClient()
    _dispatch(client, "memrack_write", {"content": "one fact"})
    assert client.calls[0][1] == "explicit"
    assert client.calls[0][3] == {"session_id": ""}


def test_write_handler_refuses_empty_content_and_unknown_kind():
    client = FakeClient()
    empty = _dispatch(client, "memrack_write", {"content": "   "})
    assert empty["error"] == "content required"
    bad_kind = _dispatch(client, "memrack_write", {"content": "one fact", "kind": "episodic"})
    assert "error" in bad_kind
    assert "explicit|curated" in bad_kind["hint"]
    assert client.calls == []


def test_write_handler_turns_a_client_failure_into_an_error_answer():
    def boom(kind, content, kw):
        raise RuntimeError("disk full")

    client = FakeClient(write_answer=boom)
    out = _dispatch(client, "memrack_write", {"content": "one fact"})
    assert out["error"] == "write failed: RuntimeError: disk full"


# ── memrack_status ───────────────────────────────────────────────────────────


def test_status_handler_returns_the_client_status():
    client = FakeClient(status={"ok": True, "mode": "embedded", "rack": {}})
    assert _dispatch(client, "memrack_status", {}) == {
        "ok": True,
        "mode": "embedded",
        "rack": {},
    }
    assert client.calls == [("status",)]


# ── memrack_buffer_read ──────────────────────────────────────────────────────


class _FakeOps:
    def __init__(self, summary=None):
        self.limits = []
        self._summary = summary

    def summary(self, limit=12):
        self.limits.append(limit)
        return self._summary if self._summary is not None else {"turn": 2, "pins": []}


def test_buffer_read_handler_reads_the_wm_summary():
    ops = _FakeOps({"turn": 4, "pins": [{"ref": "base-db:1"}]})
    client = FakeClient()
    out = _dispatch(client, "memrack_buffer_read", {"limit": 5}, wm=ops)
    assert ops.limits == [5]
    assert out["turn"] == 4
    assert out["pins"] == [{"ref": "base-db:1"}]
    assert out["enabled"] is True
    assert "read-only view" in out["note"]
    assert client.calls == [], "an injected WM never asks the client for one"


def test_buffer_read_handler_defaults_and_clamps_the_limit():
    ops = _FakeOps()
    client = FakeClient()
    _dispatch(client, "memrack_buffer_read", {}, wm=ops)
    _dispatch(client, "memrack_buffer_read", {"limit": 999}, wm=ops)
    _dispatch(client, "memrack_buffer_read", {"limit": "lots"}, wm=ops)
    assert ops.limits == [12, 32, 12]


def test_buffer_read_handler_asks_the_client_for_the_session_wm():
    ops = _FakeOps()
    client = FakeWmClient(wm=ops)
    out = _dispatch(client, "memrack_buffer_read", {}, session_id="S9")
    assert out["enabled"] is True
    assert ("wm", "S9") in client.calls
    assert ops.limits == [12]


def test_buffer_read_handler_uses_the_real_wm_ops():
    ops = WmOps({})
    client = FakeWmClient(wm=ops)
    out = _dispatch(client, "memrack_buffer_read", {"limit": 3})
    assert out["enabled"] is True
    assert out["size"] == 0


def test_buffer_read_handler_without_wm_is_an_honest_error():
    client = FakeClient()
    out = _dispatch(client, "memrack_buffer_read", {})
    assert out["enabled"] is False
    assert "error" in out
    assert "embedded" in out["hint"] or "session buffer" in out["error"]


# ── memrack_vec_add ──────────────────────────────────────────────────────────


class _DaemonLikeClient:
    """A client shaped like DaemonMemoryClient: NO local rack, only the contract.

    `memrack_vec_add` must hand the validated payload to `client.ingest(...)` —
    reaching for `client.rack` (embedded-only) is exactly the bug this pins.
    """

    def __init__(self, answer=None):
        self.calls = []
        self._answer = answer if answer is not None else {
            "status": "queued",
            "source_ref": "wiki/relay.md",
            "job_id": 5,
            "chunks_total": 2,
            "chunks_done": 0,
        }

    def ingest(self, source_ref, **kw):
        self.calls.append((source_ref, kw))
        if callable(self._answer):
            return self._answer(source_ref, kw)
        return dict(self._answer)


def test_vec_add_delegates_to_the_client_ingest_seam():
    client = _DaemonLikeClient()
    assert not hasattr(client, "rack")
    out = _dispatch(
        client,
        "memrack_vec_add",
        {
            "source_ref": "wiki/relay.md",
            "text": "relay port 443",
            "chunk_chars": 900,
            "chunk_overlap": 40,
            "pages": None,
        },
    )
    assert out == {
        "status": "queued",
        "source_ref": "wiki/relay.md",
        "job_id": 5,
        "chunks_total": 2,
        "chunks_done": 0,
    }
    assert client.calls == [
        (
            "wiki/relay.md",
            {"text": "relay port 443", "chunk_chars": 900, "chunk_overlap": 40},
        )
    ]


def test_vec_add_filters_arguments_outside_the_schema():
    client = _DaemonLikeClient()
    _dispatch(
        client,
        "memrack_vec_add",
        {"source_ref": "r", "path": "/docs/x.md", "bogus": 1, "text": None},
    )
    assert client.calls == [("r", {"path": "/docs/x.md"})]


def test_vec_add_refuses_missing_source_ref_and_dual_payload_before_the_client():
    client = _DaemonLikeClient()
    no_ref = _dispatch(client, "memrack_vec_add", {"text": "body"})
    assert "source_ref" in no_ref["error"] and "hint" in no_ref
    both = _dispatch(
        client, "memrack_vec_add", {"source_ref": "r", "text": "t", "path": "p"}
    )
    assert "exactly ONE" in both["error"]
    neither = _dispatch(client, "memrack_vec_add", {"source_ref": "r"})
    assert "exactly ONE" in neither["error"]
    assert client.calls == []


def test_vec_add_preserves_an_honest_client_error_answer():
    client = _DaemonLikeClient(
        answer={
            "error": "the vec backend is not in the rack (toggle 'vec_in_rack' on "
            "in the memrack config)",
            "hint": "client-side hint: memrack_status shows the cards",
        }
    )
    out = _dispatch(client, "memrack_vec_add", {"source_ref": "r", "text": "t"})
    assert out["error"].startswith("the vec backend is not in the rack")
    assert out["hint"] == "client-side hint: memrack_status shows the cards"


def test_vec_add_turns_a_client_ingest_failure_into_an_error_answer():
    def boom(_ref, _kw):
        raise ValueError("pypdf missing")

    client = _DaemonLikeClient(answer=boom)
    out = _dispatch(client, "memrack_vec_add", {"source_ref": "r", "text": "t"})
    assert out["error"] == "vec ingest failed: ValueError: pypdf missing"
    assert out["source_ref"] == "r"


def test_vec_add_with_a_daemon_client_posts_v1_ingest():
    from memrack_core.client import DaemonMemoryClient
    from tests.core.test_client import _Stub

    stub = _Stub(
        {
            ("POST", "/v1/ingest"): lambda body, headers: (
                202,
                {
                    "status": "queued",
                    "source_ref": body["source_ref"],
                    "job_id": 11,
                    "chunks_est": 2,
                    "chunks_total": 2,
                    "chunks_done": 0,
                    "queue_len": 1,
                },
            )
        }
    )
    try:
        client = DaemonMemoryClient(stub.url, token="tok-1")
        assert not hasattr(client, "rack")
        registry_obj = builtin_registry(client)
        raw = registry_obj.render(
            "memrack_vec_add",
            {
                "source_ref": "wiki/relay.md",
                "path": "/daemon-host/docs/relay.md",
                "chunk_chars": 800,
                "chunk_overlap": 20,
            },
        )
        answer = json.loads(raw)
        assert answer == {
            "status": "queued",
            "source_ref": "wiki/relay.md",
            "job_id": 11,
            "chunks_est": 2,
            "chunks_total": 2,
            "chunks_done": 0,
            "queue_len": 1,
        }
        sent = stub.requests[-1]
        assert (sent["method"], sent["path"]) == ("POST", "/v1/ingest")
        assert sent["body"] == {
            "source_ref": "wiki/relay.md",
            "path": "/daemon-host/docs/relay.md",
            "chunk_chars": 800,
            "chunk_overlap": 20,
        }
        assert sent["headers"]["authorization"] == "Bearer tok-1"
    finally:
        stub.stop()


def test_vec_add_with_a_daemon_client_refuses_pages_honestly():
    from memrack_core.client import DaemonMemoryClient
    from tests.core.test_client import _Stub

    stub = _Stub({})
    try:
        client = DaemonMemoryClient(stub.url)
        out = _dispatch(
            client,
            "memrack_vec_add",
            {"source_ref": "wiki:doc.pdf", "path": "/x/doc.pdf", "pages": 2},
        )
        assert out["error"] == "pages is only supported in embedded mode"
        assert "hint" in out
        assert stub.requests == []
    finally:
        stub.stop()


def test_vec_add_with_a_daemon_client_reports_http_errors_honestly():
    from memrack_core.client import DaemonMemoryClient
    from tests.core.test_client import _Stub

    stub = _Stub(
        {
            ("POST", "/v1/ingest"): lambda body, headers: (
                503,
                {"error": "no ingest backend", "error_kind": "ingest_unavailable"},
            )
        }
    )
    try:
        client = DaemonMemoryClient(stub.url)
        out = _dispatch(client, "memrack_vec_add", {"source_ref": "r", "text": "t"})
        assert "HTTP 503" in out["error"]
        assert out["error_kind"] == "daemon_http_error"
        assert "hint" in out
        assert "status" not in out
    finally:
        stub.stop()


def test_vec_add_with_a_degraded_client_never_writes_locally(monkeypatch):
    from memrack_core.client import DegradedMemoryClient
    from memrack_core.ltm.backends.vec import VecBackend

    spy = []
    monkeypatch.setattr(
        VecBackend,
        "add_source",
        lambda self, **payload: spy.append(payload) or {"status": "ingested"},
    )
    client = DegradedMemoryClient("http://127.0.0.1:8765")
    out = _dispatch(client, "memrack_vec_add", {"source_ref": "r", "text": "t"})
    assert out["error_kind"] == "degraded"
    assert out["error"]
    assert "hint" in out
    assert spy == [], "degraded mode must not touch any local vec backend"


# ── memrack_dock ─────────────────────────────────────────────────────────────


def test_dock_list_delegates_to_the_docking_machine(monkeypatch, tmp_path):
    seen = {}

    def fake_list(offers=None, hermes_home=None):
        seen["offers"] = offers
        seen["hermes_home"] = hermes_home
        return {"offers": [], "cards": []}

    monkeypatch.setattr(registry.docking, "dock_list", fake_list)
    client = FakeClient()
    out = _dispatch(client, "memrack_dock", {"action": "list"}, hermes_home=str(tmp_path))
    assert out == {"offers": [], "cards": []}
    assert seen == {"offers": None, "hermes_home": str(tmp_path)}
    assert client.calls == []


def test_dock_offer_probe_and_refresh_route_to_dock(monkeypatch, tmp_path):
    seen = []

    def fake_dock(provider, *, probe=False, refresh=False, loader=None, offers=None, hermes_home=None):
        seen.append((provider, probe, refresh, loader, offers, hermes_home))
        return {"provider": provider, "status": "fake"}

    monkeypatch.setattr(registry.docking, "dock", fake_dock)
    client = FakeClient()
    def loader():
        return None

    _dispatch(client, "memrack_dock", {"action": "offer", "provider": "honcho"},
              hermes_home=str(tmp_path), loader=loader, offers=[{"name": "honcho"}])
    _dispatch(client, "memrack_dock", {"action": "probe", "provider": "honcho"},
              hermes_home=str(tmp_path))
    _dispatch(client, "memrack_dock", {"action": "refresh", "provider": "honcho"},
              hermes_home=str(tmp_path))
    assert [row[1:3] for row in seen] == [(False, False), (True, False), (False, True)]
    assert seen[0][0] == "honcho"
    assert seen[0][3] is loader
    assert seen[0][4] == [{"name": "honcho"}]
    assert seen[0][5] == str(tmp_path)


def test_dock_show_and_remove_route_to_the_machine(monkeypatch, tmp_path):
    seen = []
    monkeypatch.setattr(
        registry.docking, "dock_show",
        lambda provider, hermes_home=None: seen.append(("show", provider, hermes_home)) or {"ok": 1},
    )
    monkeypatch.setattr(
        registry.docking, "dock_remove",
        lambda provider, hermes_home=None: seen.append(("remove", provider, hermes_home)) or {"ok": 2},
    )
    client = FakeClient()
    assert _dispatch(client, "memrack_dock", {"action": "show", "provider": "honcho"},
                     hermes_home=str(tmp_path)) == {"ok": 1}
    assert _dispatch(client, "memrack_dock", {"action": "remove", "provider": "honcho"},
                     hermes_home=str(tmp_path)) == {"ok": 2}
    assert seen == [
        ("show", "honcho", str(tmp_path)),
        ("remove", "honcho", str(tmp_path)),
    ]


def test_dock_refuses_missing_provider_and_unknown_action():
    client = FakeClient()
    missing = _dispatch(client, "memrack_dock", {"action": "probe"})
    assert "provider required" in missing["error"]
    assert missing["hint"] == (
        "actions: list (no args) | offer | probe | show | refresh | remove "
        "(+ provider)"
    )
    unknown = _dispatch(client, "memrack_dock", {"action": "nope", "provider": "honcho"})
    assert "unknown dock action" in unknown["error"]
    assert client.calls == []


# ── memrack_card_review ──────────────────────────────────────────────────────


def test_card_review_handler_delegates_to_the_reviewer():
    seen = {}

    def fake_review(backend, best_for, limits, *, hermes_home=None):
        seen.update(backend=backend, best_for=best_for, limits=limits, hermes_home=hermes_home)
        return {"provider": backend, "status": "reviewed"}

    client = FakeClient()
    out = _dispatch(
        client,
        "memrack_card_review",
        {"backend": "honcho", "best_for": "recall", "limits": "small"},
        hermes_home="/tmp/h",
        review_fn=fake_review,
    )
    assert out == {"provider": "honcho", "status": "reviewed"}
    assert seen == {
        "backend": "honcho",
        "best_for": "recall",
        "limits": "small",
        "hermes_home": "/tmp/h",
    }


def test_card_review_handler_turns_a_seam_failure_into_an_error_answer():
    def boom(backend, best_for, limits, *, hermes_home=None):
        raise RuntimeError("surface exploded")

    client = FakeClient()
    out = _dispatch(
        client,
        "memrack_card_review",
        {"backend": "honcho", "best_for": "x", "limits": "y"},
        review_fn=boom,
    )
    assert out["error"] == "card review failed: RuntimeError: surface exploded"


def _dock_dir(home):
    path = Path(home) / "plugins" / "memrack" / "backends.d"
    path.mkdir(parents=True, exist_ok=True)
    return path


def test_card_review_default_writer_reviews_a_docked_card(tmp_path):
    dock_dir = _dock_dir(tmp_path)
    card = dock_dir / "fakesvc.yaml"
    card.write_text(
        "name: fakesvc\ndraft: true\nbest_for: ''\nlimits: ''\n"
        "mirror_decision: mirror\nrevisions: []\n",
        encoding="utf-8",
    )
    client = FakeClient()
    out = _dispatch(
        client,
        "memrack_card_review",
        {"backend": "fakesvc", "best_for": "recall of facts", "limits": "text only"},
        hermes_home=str(tmp_path),
    )
    assert out["status"] == "reviewed"
    assert out["card"] == "fakesvc.yaml"
    assert out["best_for"] == "recall of facts"
    assert out["limits"] == "text only"
    assert out["revisions"] == 1
    import yaml

    written = yaml.safe_load(card.read_text(encoding="utf-8"))
    assert written["best_for"] == "recall of facts"
    assert written["limits"] == "text only"
    assert "draft" not in written
    assert written["mirror_decision"] == "mirror", "review keeps the recorded decisions"
    (revision,) = written["revisions"]
    assert revision["source"] == "chat-confirm"
    assert revision["timestamp"].endswith("Z")
    assert card.stat().st_mode & 0o777 == 0o600


def test_card_review_refuses_unknown_parked_and_invalid_names(tmp_path):
    dock_dir = _dock_dir(tmp_path)
    (dock_dir / "disabled-parked.yaml").write_text("name: parked\ndraft: true\n", encoding="utf-8")
    unknown = review_card("honcho", "b", "l", hermes_home=str(tmp_path))
    assert "no dock card on file for 'honcho'" in unknown["error"]
    parked = review_card("parked", "b", "l", hermes_home=str(tmp_path))
    assert "parked" in parked["error"]
    invalid = review_card("../escape", "b", "l", hermes_home=str(tmp_path))
    assert "error" in invalid
    assert not (dock_dir / "disabled-parked.yaml").read_text(encoding="utf-8").count("best_for")


def test_card_review_refuses_empty_texts_and_an_empty_name(tmp_path):
    dock_dir = _dock_dir(tmp_path)
    card = dock_dir / "fakesvc.yaml"
    card.write_text("name: fakesvc\ndraft: true\n", encoding="utf-8")
    blank = review_card("fakesvc", "valid", "   ", hermes_home=str(tmp_path))
    assert "BOTH texts non-empty" in blank["error"]
    no_name = review_card("", "a", "b", hermes_home=str(tmp_path))
    assert "needs the docked backend's name" in no_name["error"]
    assert yaml_load(card)["draft"] is True, "nothing written on a refused review"


def yaml_load(path):
    import yaml

    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


# ── audit: dock + card_review are local host-profile operations ──────────────


def test_dock_list_works_with_a_daemon_client_without_touching_it(monkeypatch, tmp_path):
    """Audit contract-lock: `memrack_dock` reads the local host profile only.

    The docking machine never goes over the daemon store and never reaches for
    `client.rack`: a DaemonMemoryClient is inert here — no HTTP, no store.
    """
    from memrack_core.client import DaemonMemoryClient
    from tests.core.test_client import _closed_port_url

    client = DaemonMemoryClient(_closed_port_url())
    assert not hasattr(client, "rack")
    touched = []
    monkeypatch.setattr(
        client, "_request_json", lambda *a, **k: touched.append(a) or {}
    )
    out = _dispatch(
        client,
        "memrack_dock",
        {"action": "list"},
        hermes_home=str(tmp_path),
        offers=[],
    )
    assert out == {"offers": [], "cards": []}
    assert touched == []


def test_card_review_works_with_a_daemon_client_without_touching_it(
    monkeypatch, tmp_path
):
    """Audit contract-lock: `memrack_card_review` writes the local card file only."""
    from memrack_core.client import DaemonMemoryClient
    from tests.core.test_client import _closed_port_url

    client = DaemonMemoryClient(_closed_port_url())
    assert not hasattr(client, "rack")
    touched = []
    monkeypatch.setattr(
        client, "_request_json", lambda *a, **k: touched.append(a) or {}
    )
    dock_dir = _dock_dir(tmp_path)
    card = dock_dir / "fakesvc.yaml"
    card.write_text(
        "name: fakesvc\ndraft: true\nbest_for: ''\nlimits: ''\nmirror_decision: mirror\n",
        encoding="utf-8",
    )
    out = _dispatch(
        client,
        "memrack_card_review",
        {"backend": "fakesvc", "best_for": "recall of facts", "limits": "text only"},
        hermes_home=str(tmp_path),
    )
    assert out["status"] == "reviewed"
    assert yaml_load(card)["best_for"] == "recall of facts"
    assert touched == []


# ── memrack_import ───────────────────────────────────────────────────────────


def test_import_handler_imports_builtin_memory_entries(tmp_path):
    mem_dir = Path(tmp_path) / "memories"
    mem_dir.mkdir()
    entry_a = "the relay listens on port 443 behind the tunnel"
    entry_b = "the backup runs every night at 02:00 local time"
    (mem_dir / "MEMORY.md").write_text(
        f"{entry_a}\n§\n{entry_b}\n§\ntiny", encoding="utf-8"
    )
    answers = iter([{"status": "stored"}, {"status": "duplicate"}])
    client = FakeClient(write_answer=lambda kind, content, kw: next(answers))
    out = _dispatch(client, "memrack_import", {"source": "memory"}, hermes_home=str(tmp_path))
    assert out["imported"] == 1
    assert out["duplicates"] == 1
    assert out["errors"] == []
    assert out["files"] == [
        {"file": "MEMORY.md", "entries": 2, "imported": 1, "duplicates": 1}
    ]
    writes = [call for call in client.calls if call[0] == "write"]
    assert len(writes) == 2
    assert writes[0][1] == "explicit"
    assert writes[0][2] == entry_a
    assert writes[0][3]["tags"] == ["import:MEMORY.md"]
    assert writes[0][3]["target_hint"].startswith("builtin:MEMORY.md#")
    assert len(writes[0][3]["target_hint"]) == len("builtin:MEMORY.md#") + 8
    assert writes[1][3]["target_hint"].startswith("builtin:MEMORY.md#")


def test_import_handler_handles_both_files_and_missing_ones(tmp_path):
    mem_dir = Path(tmp_path) / "memories"
    mem_dir.mkdir()
    (mem_dir / "USER.md").write_text("the user prefers metric units everywhere", encoding="utf-8")
    client = FakeClient()
    out = _dispatch(client, "memrack_import", {"source": "both"}, hermes_home=str(tmp_path))
    assert out["imported"] == 1
    files = {row["file"]: row for row in out["files"]}
    assert files["MEMORY.md"]["note"] == "not present"
    assert files["USER.md"]["entries"] == 1
    assert client.calls[0][3]["tags"] == ["import:USER.md"]


def test_import_handler_refuses_a_bad_source():
    client = FakeClient()
    out = _dispatch(client, "memrack_import", {"source": "everything"})
    assert out["error"] == "source: memory|user|both"
    assert client.calls == []


def test_import_handler_isolates_write_failures(tmp_path):
    mem_dir = Path(tmp_path) / "memories"
    mem_dir.mkdir()
    (mem_dir / "MEMORY.md").write_text(
        "first entry long enough\n§\nsecond entry long enough", encoding="utf-8"
    )

    def flaky(kind, content, kw):
        if content.startswith("first"):
            raise RuntimeError("locked")
        return {"status": "stored"}

    client = FakeClient(write_answer=flaky)
    out = _dispatch(client, "memrack_import", {"source": "memory"}, hermes_home=str(tmp_path))
    assert out["imported"] == 1
    assert len(out["errors"]) == 1
    assert out["errors"][0]["file"] == "MEMORY.md"
    assert "locked" in out["errors"][0]["error"]


# ── registry dispatch smoke + package surface ────────────────────────────────


def test_builtin_registry_dispatch_runs_the_handlers():
    client = FakeClient(status={"ok": True})
    reg = builtin_registry(client)
    assert reg.dispatch("memrack_status") == {"ok": True}
    assert reg.render("memrack_status") == json.dumps({"ok": True}, indent=2, ensure_ascii=False)


def test_tools_package_exports_the_surface_lazily():
    from memrack_core import tools

    assert tools.namechain.NAME_CAP == 64
    assert tools.mirror.MirrorMap is mirror.MirrorMap
    assert tools.ToolSpec is ToolSpec
    assert tools.builtin_tool_specs is builtin_tool_specs
    assert tools.schemas is schemas
    assert tools.registry is registry
    with pytest.raises(AttributeError):
        _ = tools.no_such_attribute


# ── import law (AST + runtime) ───────────────────────────────────────────────


def _tools_files():
    return sorted(_TOOLS_DIR.glob("*.py"))


def _imports_with_function_depth(tree):
    """Every import as (node, inside_function)."""
    found = []

    def walk(node, inside_function):
        for child in ast.iter_child_nodes(node):
            nested = inside_function or isinstance(child, (ast.FunctionDef, ast.AsyncFunctionDef))
            if isinstance(child, (ast.Import, ast.ImportFrom)):
                found.append((child, nested))
            walk(child, nested)

    walk(tree, False)
    return found


def test_tools_import_law_ast():
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    third_party = {"yaml", "sqlite_vec"}
    legacy = {"memrack", "backends", "buffer", "config_schema", "cli"}
    for path in _tools_files():
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node, inside_function in _imports_with_function_depth(tree):
            if isinstance(node, ast.Import):
                tops = [alias.name.split(".")[0] for alias in node.names]
            elif node.level:
                assert node.level == 1, f"{path}: relative escape level={node.level}"
                continue
            elif node.module:
                tops = [node.module.split(".")[0]]
            else:
                continue
            for top in tops:
                assert top not in legacy, f"{path}: legacy import {top}"
                assert top not in {"agent", "plugins"}, f"{path}: forbidden import {top}"
                assert not top.startswith("hermes"), f"{path}: hermes import {top}"
                if top in third_party:
                    assert inside_function, (
                        f"{path}: third-party import {top} must be lazy (inside a function)"
                    )
                    continue
                assert top in allowed, f"{path}: non-stdlib import {top}"
        for node in ast.walk(tree):
            if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
                assert node.func.id not in {"print", "__import__"}, f"{path}: {node.func.id}()"


def test_namechain_and_mirror_are_stdlib_only():
    """LTM docking and the catalog proxy import them: no package import allowed."""
    for name in ("namechain.py", "mirror.py"):
        path = _TOOLS_DIR / name
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                for alias in node.names:
                    top = alias.name.split(".")[0]
                    assert top in set(sys.stdlib_module_names), f"{path}: {alias.name}"
            elif isinstance(node, ast.ImportFrom):
                if node.level:
                    continue
                top = (node.module or "").split(".")[0]
                if top == "memrack_core":
                    assert node.module == "memrack_core.tools.namechain", (
                        f"{path}: only namechain may be imported, got {node.module}"
                    )
                    continue
                assert top in set(sys.stdlib_module_names), f"{path}: {node.module}"


def test_tools_package_import_pulls_no_ltm_or_registry():
    code = (
        "import sys, memrack_core.tools;"
        "assert 'memrack_core.ltm' not in sys.modules, 'ltm eager geladen';"
        "assert 'memrack_core.tools.registry' not in sys.modules, 'registry eager geladen';"
        "assert memrack_core.tools.NAME_CAP == 64"
    )
    proc = subprocess.run(
        [sys.executable, "-c", code],
        cwd=str(_REPO),
        capture_output=True,
        text=True,
        timeout=60,
        check=False,
    )
    assert proc.returncode == 0, proc.stderr
