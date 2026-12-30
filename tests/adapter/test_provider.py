"""tests/adapter/test_provider.py — the Hermes memory-provider adapter.

Hooks map onto the client / the flows; the adapter is mode-agnostic (embedded
and daemon clients see identical calls) and every hook failure is honest
(empty string / None / error dict), never a crash.
"""

import json
import time
from pathlib import Path

import pytest

from memrack_core.flows import automatic_recall as automatic_recall_flow
from memrack_core.flows import maintenance as maintenance_flow
from memrack_core.kernel import telemetry
from memrack_core.tools import registry as tool_registry

from memrack_hermes import provider as provider_mod
from memrack_hermes.provider import (
    PROVIDER_NAME,
    MemrackMemoryProvider,
    SessionWmStore,
    bind_memory_provider,
)

from ._fakes import FakeClient, StubMemoryProviderABC, hit


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


def _provider(client=None, *, config=None, session="s1", **init_kw):
    client = client if client is not None else FakeClient()
    p = MemrackMemoryProvider(config=config, client=client)
    p.initialize(session, **init_kw)
    return p


# ── identity + ABC binding ───────────────────────────────────────────────────


def test_provider_name_and_availability():
    p = MemrackMemoryProvider(client=FakeClient())
    assert p.name == PROVIDER_NAME == "memrack"
    assert p.is_available() is True


def test_provider_binds_to_host_abc_with_required_members():
    cls = bind_memory_provider(StubMemoryProviderABC)
    assert issubclass(cls, StubMemoryProviderABC)
    p = cls(client=FakeClient())
    assert isinstance(p, StubMemoryProviderABC)
    for hook in (
        "initialize",
        "get_tool_schemas",
        "handle_tool_call",
        "system_prompt_block",
        "prefetch",
        "queue_prefetch",
        "recall_status",
        "sync_turn",
        "on_turn_start",
        "on_session_switch",
        "on_session_end",
        "on_pre_compress",
        "on_delegation",
        "on_memory_write",
        "identity_signature",
        "backup_paths",
        "get_config_schema",
        "save_config",
        "read_config_fields",
        "write_config_fields",
        "shutdown",
    ):
        assert callable(getattr(p, hook)), hook


# ── initialize / mode resolution ─────────────────────────────────────────────


def test_initialize_resolves_client_via_factory_and_records_session(monkeypatch, tmp_path):
    built = []

    def fake_make_client(home, config, session_id=""):
        built.append((home, config, session_id))
        return FakeClient()

    monkeypatch.setattr(provider_mod, "_make_client", fake_make_client)
    p = MemrackMemoryProvider()
    p.initialize("sess-1", hermes_home=str(tmp_path))
    assert len(built) == 1
    home, config, session_id = built[0]
    assert Path(home).resolve() == tmp_path.resolve()
    assert session_id == "sess-1"
    assert config is not None
    assert isinstance(p._client, FakeClient)
    assert p.is_available() is True


def test_initialize_failure_is_honest_and_does_not_raise(monkeypatch, tmp_path):
    def boom(*_a, **_kw):
        raise RuntimeError("no store for you")

    monkeypatch.setattr(provider_mod, "_make_client", boom)
    p = MemrackMemoryProvider()
    p.initialize("sess-1", hermes_home=str(tmp_path))
    assert p.is_available() is False
    assert "no store for you" in p.unavailable_reason()
    assert p.prefetch("relay") == ""
    status = p.recall_status()
    assert status is not None and "no store for you" in (status.get("error") or "")
    assert p.on_memory_write("add", "memory", "x")["error"]
    assert p.system_prompt_block() == ""


# ── prefetch -> automatic_recall (touch=False) ───────────────────────────────


def test_prefetch_runs_automatic_recall_with_touch_false(monkeypatch):
    calls = []
    real_run = automatic_recall_flow.run

    def spy_run(*args, **kwargs):
        calls.append((args, kwargs))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(automatic_recall_flow, "run", spy_run)
    client = FakeClient(search_results=[hit(content="relay listens on 443")])
    p = _provider(client)
    out = p.prefetch("relay", session_id="s1")
    assert isinstance(out, str)
    assert "relay listens on 443" in out
    assert len(calls) == 1
    _args, kwargs = calls[0]
    assert kwargs.get("search_fn") is not None
    search_calls = [c for c in client.calls if c[0] == "search"]
    assert len(search_calls) == 1
    _name, req, search_kw = search_calls[0]
    assert "relay" in req["query"]
    assert search_kw.get("touch") is False
    assert p._store.wm("s1").pinboard.size == 1
    status = p.recall_status()
    assert status["hits"] == 1
    assert status["selected"] >= 1
    assert status["error"] is None


def test_prefetch_empty_query_uses_queued_query():
    client = FakeClient()
    p = _provider(client)
    assert p.queue_prefetch("relay port", session_id="s1") is None
    out = p.prefetch("", session_id="s1")
    assert isinstance(out, str)
    search_calls = [c for c in client.calls if c[0] == "search"]
    assert len(search_calls) == 1
    assert "relay port" in search_calls[0][1]["query"]


def test_prefetch_applies_prefetch_max_chars_budget():
    long_text = "relay " + "x" * 300
    client = FakeClient(search_results=[hit(content=long_text)])
    p = _provider(client, config={"ltm": {"prefetch_max_chars": 60}})
    out = p.prefetch("relay", session_id="s1")
    assert out.startswith(out[:60])
    assert out[:60] in out
    assert "truncated (prefetch_max_chars)" in out
    assert "[" in out


def test_prefetch_error_is_honest_empty_string_and_recorded(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("flow exploded")

    monkeypatch.setattr(automatic_recall_flow, "run", boom)
    p = _provider(FakeClient())
    assert p.prefetch("relay", session_id="s1") == ""
    status = p.recall_status()
    assert "flow exploded" in (status.get("error") or "")


def test_prefetch_swallows_client_search_errors():
    client = FakeClient(failing={"search"})
    p = _provider(client)
    assert p.prefetch("relay", session_id="s1") == ""
    status = p.recall_status()
    assert status["hits"] == 0


def test_recall_status_reflects_only_the_last_prefetch():
    p = _provider(FakeClient(search_results=[hit()]))
    assert p.recall_status() is None
    p.prefetch("relay", session_id="s1")
    assert p.recall_status()["hits"] == 1
    client2 = FakeClient(search_results=[])
    p2 = _provider(client2)
    p2.prefetch("relay", session_id="s1")
    assert p2.recall_status()["hits"] == 0


# ── sync_turn -> maintenance / observe ───────────────────────────────────────


def test_sync_turn_runs_maintenance_tick_and_observes(monkeypatch):
    calls = []
    real_run = maintenance_flow.run

    def spy_run(*args, **kwargs):
        calls.append((args, kwargs))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(maintenance_flow, "run", spy_run)
    p = _provider(FakeClient())
    wm = p._store.wm("s1")
    assert wm.turn == 0
    out = p.sync_turn("hi there", "hello back", session_id="s1")
    assert isinstance(out, dict)
    assert out["turn"] == 1
    assert wm.turn == 1
    assert len(calls) == 1
    assert wm.summary()["hint"] is not None


def test_sync_turn_with_empty_content_is_a_noop():
    p = _provider(FakeClient())
    assert p.sync_turn("", "", session_id="s1") is None
    assert p._store.wm("s1").turn == 0


def test_on_turn_start_observes_the_message():
    p = _provider(FakeClient())
    assert p.on_turn_start(3, "relay question", session_id="s1") is None
    summary = p._store.wm("s1").summary()
    assert summary["observed_turn"] == 3
    assert summary["hint"] is not None


# ── on_memory_write -> write / mirror ────────────────────────────────────────


def test_on_memory_write_add_mirrors_via_client_write():
    client = FakeClient()
    p = _provider(client)
    out = p.on_memory_write("add", "memory", "the user prefers vim")
    assert out["status"] == "stored"
    writes = [c for c in client.calls if c[0] == "write"]
    assert len(writes) == 1
    _name, kind, content, kwargs = writes[0]
    assert kind == "explicit"
    assert content == "the user prefers vim"
    assert kwargs["session_id"] == "s1"
    assert any("mirror" in tag for tag in kwargs.get("tags", []))


def test_on_memory_write_suppressed_for_automatic_contexts():
    client = FakeClient()
    p = _provider(client, agent_context="cron")
    out = p.on_memory_write("add", "memory", "x")
    assert out["status"] == "skipped"
    assert "cron" in out["reason"]
    assert not [c for c in client.calls if c[0] == "write"]


def test_on_memory_write_subagent_context_is_suppressed():
    client = FakeClient()
    p = _provider(client, agent_context="subagent")
    out = p.on_memory_write("add", "memory", "x")
    assert out["status"] == "skipped"
    assert not [c for c in client.calls if c[0] == "write"]


def test_on_memory_write_remove_is_an_honest_skip():
    client = FakeClient()
    p = _provider(client)
    out = p.on_memory_write("remove", "memory", "gone")
    assert out["status"] == "skipped"
    assert "remove" in out["reason"].lower()
    assert not [c for c in client.calls if c[0] == "write"]


def test_on_memory_write_empty_content_is_an_error_answer():
    client = FakeClient()
    p = _provider(client)
    out = p.on_memory_write("add", "memory", "   ")
    assert out["error"]
    assert not [c for c in client.calls if c[0] == "write"]


def test_on_memory_write_client_error_is_honest_dict():
    p = _provider(FakeClient(failing={"write"}))
    out = p.on_memory_write("add", "memory", "x")
    assert isinstance(out, dict)
    assert "error" in out


# ── tools (registry-backed) ──────────────────────────────────────────────────


def test_get_tool_schemas_equals_registry_schemas():
    client = FakeClient()
    p = _provider(client)
    expected = tool_registry.builtin_registry(
        client, hermes_home=None, session_id="s1", wm=None
    ).schemas()
    assert p.get_tool_schemas() == expected
    names = [schema["function"]["name"] for schema in p.get_tool_schemas()]
    assert names == list(tool_registry.BUILTIN_TOOL_NAMES)


def test_handle_tool_call_dispatches_write_through_the_registry():
    client = FakeClient()
    p = _provider(client)
    raw = p.handle_tool_call("memrack_write", {"content": "the fridge is in the kitchen"})
    assert isinstance(raw, str)
    answer = json.loads(raw)
    assert answer["status"] == "stored"
    writes = [c for c in client.calls if c[0] == "write"]
    assert len(writes) == 1
    _name, kind, content, kwargs = writes[0]
    assert kind == "explicit"
    assert content == "the fridge is in the kitchen"
    assert kwargs["session_id"] == "s1"


def test_handle_tool_call_search_returns_json_answer():
    client = FakeClient(search_results=[hit(content="fridge fact")])
    p = _provider(client)
    raw = p.handle_tool_call("memrack_search", {"query": "fridge"})
    answer = json.loads(raw)
    assert answer["query"] == "fridge"
    assert answer["results"][0]["content"] == "fridge fact"
    search_calls = [c for c in client.calls if c[0] == "search"]
    assert len(search_calls) == 1
    assert search_calls[0][1]["query"] == "fridge"


def test_handle_tool_call_status_and_buffer_read():
    client = FakeClient()
    p = _provider(client)
    answer = json.loads(p.handle_tool_call("memrack_status", {}))
    assert answer["mode"] == "embedded"
    buffer_answer = json.loads(p.handle_tool_call("memrack_buffer_read", {"limit": 3}))
    assert buffer_answer["enabled"] is True
    assert "pins" in buffer_answer


def test_handle_tool_call_unknown_tool_is_honest_error_json():
    p = _provider(FakeClient())
    raw = p.handle_tool_call("memrack_does_not_exist", {})
    answer = json.loads(raw)
    assert answer["error_kind"] == "unknown_tool"
    assert "memrack_search" in answer["known_tools"]


def test_handle_tool_call_vec_add_routes_through_the_client_ingest_seam():
    """`memrack_vec_add` works in both modes through `client.ingest(...)`."""
    embedded = FakeClient()
    assert not hasattr(embedded, "rack")
    answer = json.loads(
        _provider(embedded).handle_tool_call(
            "memrack_vec_add",
            {"source_ref": "wiki/relay.md", "text": "relay port 443", "chunk_chars": 900},
        )
    )
    assert answer["status"] == "ingested"
    assert [c for c in embedded.calls if c[0] == "ingest"] == [
        ("ingest", "wiki/relay.md", {"text": "relay port 443", "chunk_chars": 900})
    ]

    daemon = FakeClient(
        mode="daemon",
        url="http://127.0.0.1:8765",
        ingest_answer={
            "status": "queued",
            "source_ref": "wiki/relay.md",
            "job_id": 7,
            "chunks_total": 2,
            "chunks_done": 0,
        },
    )
    assert not hasattr(daemon, "rack")
    answer = json.loads(
        _provider(daemon).handle_tool_call(
            "memrack_vec_add", {"source_ref": "wiki/relay.md", "path": "/docs/relay.md"}
        )
    )
    assert answer == {
        "status": "queued",
        "source_ref": "wiki/relay.md",
        "job_id": 7,
        "chunks_total": 2,
        "chunks_done": 0,
    }
    assert [c for c in daemon.calls if c[0] == "ingest"] == [
        ("ingest", "wiki/relay.md", {"path": "/docs/relay.md"})
    ]


def test_handle_tool_call_without_client_is_honest_error_json(monkeypatch, tmp_path):
    monkeypatch.setattr(
        provider_mod, "_make_client", lambda *_a, **_kw: (_ for _ in ()).throw(RuntimeError("no"))
    )
    p = MemrackMemoryProvider()
    p.initialize("s1", hermes_home=str(tmp_path))
    answer = json.loads(p.handle_tool_call("memrack_write", {"content": "x"}))
    assert answer["error"]
    assert p.get_tool_schemas() == []


# ── system prompt block (static orientation only) ────────────────────────────


def test_system_prompt_block_reports_mode_and_rack_cards():
    p = _provider(FakeClient("embedded"))
    block = p.system_prompt_block()
    assert "memrack" in block
    assert "embedded" in block
    assert "base-db" in block
    assert "atomic facts" in block
    assert "fts,pointers" in block


def test_system_prompt_block_error_is_empty():
    p = _provider(FakeClient(failing={"status"}))
    assert p.system_prompt_block() == ""


# ── mode agnostic: embedded and daemon clients see identical adapter calls ───


def _run_sequence(client):
    p = _provider(client)
    p.on_turn_start(1, "relay question", session_id="s1")
    p.prefetch("relay", session_id="s1")
    p.on_memory_write("add", "memory", "the user prefers vim")
    p.sync_turn("hi", "hello", session_id="s1")
    p.handle_tool_call("memrack_write", {"content": "a fact"})
    p.handle_tool_call("memrack_search", {"query": "fact"})
    p.handle_tool_call("memrack_status", {})
    return p


def test_mode_agnostic_embedded_and_daemon_clients_make_identical_calls():
    embedded = FakeClient("embedded")
    daemon = FakeClient("daemon", url="http://127.0.0.1:8765")
    p_embedded = _run_sequence(embedded)
    p_daemon = _run_sequence(daemon)
    assert embedded.calls
    assert embedded.calls == daemon.calls
    assert p_embedded.identity_signature()["memrack.mode"] == "embedded"
    assert p_daemon.identity_signature()["memrack.mode"] == "daemon"


# ── session lifecycle ────────────────────────────────────────────────────────


def test_session_switch_rebinds_session_and_tools():
    client = FakeClient(search_results=[hit()])
    p = _provider(client)
    p.prefetch("relay", session_id="s1")
    assert p._store.wm("s1").pinboard.size == 1
    p.on_session_switch("s2")
    p.handle_tool_call("memrack_write", {"content": "in session two"})
    writes = [c for c in client.calls if c[0] == "write"]
    assert writes[-1][3]["session_id"] == "s2"
    assert p._store.wm("s2").pinboard.size == 0


def test_session_switch_reset_clears_the_working_memory():
    p = _provider(FakeClient())
    p.on_session_switch("s2")
    p._store.wm("s2").publish([hit()])
    assert p._store.wm("s2").pinboard.size == 1
    p.on_session_switch("s2", reset=True)
    assert p._store.wm("s2").pinboard.size == 0


def test_on_session_end_forgets_the_session_wm():
    p = _provider(FakeClient(search_results=[hit()]))
    p.prefetch("relay", session_id="s1")
    assert "s1" in p._store.sessions
    p.on_session_end([])
    assert "s1" not in p._store.sessions
    assert p.recall_status() is None


def test_on_pre_compress_returns_the_wm_tail_block():
    client = FakeClient(search_results=[hit(content="relay listens on 443")])
    p = _provider(client)
    p.prefetch("relay", session_id="s1")
    block = p.on_pre_compress([])
    assert "relay listens on 443" in block


def test_on_pre_compress_failure_is_empty(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("selection exploded")

    monkeypatch.setattr(
        __import__(
            "memrack_core.flows.context_selection", fromlist=["run"]
        ),
        "run",
        boom,
    )
    p = _provider(FakeClient(search_results=[hit()]))
    p.prefetch("relay", session_id="s1")
    assert p.on_pre_compress([]) == ""


def test_on_delegation_runs_a_maintenance_tick(monkeypatch):
    calls = []
    real_run = maintenance_flow.run

    def spy_run(*args, **kwargs):
        calls.append((args, kwargs))
        return real_run(*args, **kwargs)

    monkeypatch.setattr(maintenance_flow, "run", spy_run)
    p = _provider(FakeClient())
    assert p.on_delegation("do the thing", "done") is None
    assert len(calls) == 1
    assert p._store.wm("s1").turn == 1


# ── identity / backup / config surface / shutdown ────────────────────────────


def test_identity_signature_works_before_initialize_and_is_json_serializable():
    p = MemrackMemoryProvider(client=FakeClient())
    signature = p.identity_signature()
    assert json.dumps(signature)
    assert "memrack.provider" in signature
    assert signature["memrack.provider"] == "memrack"
    assert signature["memrack.mode"] == "embedded"


def test_backup_paths_walks_the_scope_files_without_initialize(tmp_path):
    from memrack_core.kernel import config as kernel_config
    from memrack_core.kernel import paths as kernel_paths

    p = MemrackMemoryProvider(client=FakeClient(), home=tmp_path)
    assert p.backup_paths() == []
    kernel_config.save_patch(tmp_path, {"ltm": {"search_top_k": 5}})
    config_file = str(kernel_paths.scope_paths(tmp_path).config_file)
    assert config_file in p.backup_paths()


def test_config_schema_declares_the_static_fields():
    p = MemrackMemoryProvider(client=FakeClient())
    fields = p.get_config_schema()
    keys = [field["key"] for field in fields]
    assert "enabled_backends" in keys
    assert "search_top_k" in keys
    assert "daemon.enabled" in keys
    assert "daemon.url" in keys
    assert "wm.enabled" in keys
    assert all("description" in field and "default" in field for field in fields)


def test_write_and_read_config_fields_roundtrip(tmp_path):
    p = MemrackMemoryProvider(client=FakeClient())
    p.write_config_fields(
        {
            "daemon.enabled": "true",
            "daemon.url": "http://127.0.0.1:9999",
            "search_top_k": "5",
            "wm.enabled": "true",
            "wm.budget_tokens": 250,
        },
        str(tmp_path),
    )
    fields = p.read_config_fields(str(tmp_path))
    assert fields["values"]["daemon.enabled"] is True
    assert fields["values"]["daemon.url"] == "http://127.0.0.1:9999"
    assert fields["values"]["search_top_k"] == 5
    assert fields["values"]["wm.enabled"] is True
    assert fields["values"]["wm.budget_tokens"] == 250
    assert fields["placeholders"]["search_top_k"] == 8


def test_write_config_fields_refuses_invalid_values(tmp_path):
    p = MemrackMemoryProvider(client=FakeClient())
    with pytest.raises(ValueError):
        p.write_config_fields({"search_top_k": "lots"}, str(tmp_path))
    with pytest.raises(ValueError):
        p.write_config_fields({"daemon.port": "not-a-port"}, str(tmp_path))
    with pytest.raises(ValueError):
        p.write_config_fields({"wm.enabled": "maybe"}, str(tmp_path))
    # nothing half-written by the refused writes
    values = p.read_config_fields(str(tmp_path))["values"]
    assert values.get("daemon.port") != "not-a-port"
    assert values.get("search_top_k") != "lots"
    from memrack_core.kernel import paths as kernel_paths

    assert not kernel_paths.scope_paths(tmp_path).config_file.exists()


def test_save_config_writes_the_scope_config(tmp_path):
    p = MemrackMemoryProvider(client=FakeClient())
    p.save_config({"enabled_backends": "base-db,wiki", "search_top_k": 12}, str(tmp_path))
    fields = p.read_config_fields(str(tmp_path))
    assert fields["values"]["enabled_backends"] == "base-db,wiki"
    assert fields["values"]["search_top_k"] == 12


def test_shutdown_closes_the_client_and_clears_the_wm():
    client = FakeClient()
    p = _provider(client)
    p.prefetch("relay", session_id="s1")
    p.shutdown()
    assert client.closed is True
    assert client.calls[-1][0] == "close"
    assert p._store.sessions == []
    assert p.recall_status() is None


# ── plugin entry + live embedded client ─────────────────────────────────────


class _FakePluginCtx:
    def __init__(self, *, with_engine=True):
        self.providers = []
        self.engines = []
        if with_engine:
            self.register_context_engine = self.engines.append

    def register_memory_provider(self, provider):
        self.providers.append(provider)


def test_register_binds_provider_engine_and_catalog_loader(monkeypatch):
    import memrack_hermes
    from memrack_hermes import catalog_loader

    called = []
    monkeypatch.setattr(
        catalog_loader,
        "register_provider_loader",
        lambda *args, **kwargs: called.append(True),
    )
    ctx = _FakePluginCtx()
    memrack_hermes.register(ctx)
    assert len(ctx.providers) == 1
    provider = ctx.providers[0]
    assert provider.name == "memrack"
    assert callable(provider.prefetch)
    assert len(ctx.engines) == 1
    assert ctx.engines[0].name == "memrack"
    assert called == [True]


def test_register_without_context_engine_support_does_not_crash(monkeypatch):
    import memrack_hermes
    from memrack_hermes import catalog_loader

    monkeypatch.setattr(catalog_loader, "register_provider_loader", lambda *a, **kw: None)
    ctx = _FakePluginCtx(with_engine=False)
    memrack_hermes.register(ctx)
    assert len(ctx.providers) == 1


def test_resolve_mode_and_build_client_embedded(tmp_path):
    import memrack_hermes

    assert memrack_hermes.resolve_mode(tmp_path) == ("embedded", None)
    client = memrack_hermes.build_client(tmp_path)
    try:
        assert client.mode == "embedded"
        assert client.url is None
    finally:
        client.close()


def test_tool_helpers_use_the_shared_registry():
    import memrack_hermes

    client = FakeClient()
    names = [schema["function"]["name"] for schema in memrack_hermes.tool_schemas(client)]
    assert names == list(tool_registry.BUILTIN_TOOL_NAMES)
    assert memrack_hermes.tool_registry(client).names() == sorted(names)


def test_provider_live_roundtrip_over_the_embedded_client(monkeypatch, tmp_path):
    import memrack_hermes

    monkeypatch.setattr(
        provider_mod,
        "_make_client",
        lambda home, config, session_id="": memrack_hermes.build_client(
            home, config, session_id=session_id
        ),
    )
    p = MemrackMemoryProvider()
    p.initialize("s1", hermes_home=str(tmp_path))
    try:
        assert p._client.mode == "embedded"
        answer = json.loads(
            p.handle_tool_call("memrack_write", {"content": "the relay listens on port 443"})
        )
        assert answer.get("status") == "stored", answer
        found = json.loads(p.handle_tool_call("memrack_search", {"query": "relay"}))
        assert found["results"], found
        assert any(
            "relay listens on port 443" in str(hit.get("content", ""))
            for hit in found["results"]
        )
        # prefetch takes the dispatcher path: turn 1 enqueues the search and
        # renders the current (empty) pinboard; turn 2 renders arrived pins.
        first = p.prefetch("relay", session_id="s1")
        assert first == ""
        wm = p._store.wm("s1")
        deadline = time.monotonic() + 5.0
        while wm.pinboard.size == 0 and time.monotonic() < deadline:
            time.sleep(0.01)
        assert wm.pinboard.size == 1
        section = p.prefetch("relay", session_id="s1")
        assert "relay listens on port 443" in section
        block = p.system_prompt_block()
        assert "embedded" in block
        assert "base-db" in block
    finally:
        p.shutdown()


# ── fail-closed: no session id ⇒ no pinboard ─────────────────────────────────

def test_session_store_has_no_shared_empty_bucket():
    store = SessionWmStore()
    assert store.wm("") is None
    assert store.wm("   ") is None
    assert store.sessions == []


def test_provider_without_session_id_has_no_working_memory():
    p = _provider(client=FakeClient(search_results=[hit()]), session="")
    assert p._store.wm("") is None
    assert p.prefetch("relay") == ""
    record = p.recall_status()
    assert record is not None and "no session id" in (record.get("error") or "")
    assert p.sync_turn("user text", "assistant text") is None
    assert p.on_pre_compress([]) == ""
    p.on_turn_start(1, "hello")       # degrades, never raises
    p.on_delegation("task", "result")  # degrades, never raises
    block = p.system_prompt_block()
    assert "no session id" in block or "working memory: off" in block
    assert p._store.sessions == []


def test_session_switch_to_empty_session_drops_working_memory():
    p = _provider(FakeClient(search_results=[hit()]))
    p.prefetch("relay", session_id="s1")
    assert p._store.wm("s1") is not None
    p.on_session_switch("")
    assert p._store.wm("") is None
    assert p.prefetch("relay") == ""
