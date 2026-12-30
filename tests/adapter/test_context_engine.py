"""tests/adapter/test_context_engine.py — ContextEngine Form A (hermes adapter).

Form A: `compress`/`should_compress` delegate to the built-in compressor
(lazily built in `update_model`); `select_context` reads the session working
memory (`flows.context_selection.run`, tail block with budget); `on_turn_complete`
drives the maintenance flow (observe/ingest); `clone_for_agent` is cheap and
shares the client / WM store. Every path is fail-open (never crash the host).
"""

import json

import pytest

from memrack_core.flows import context_selection as context_selection_flow
from memrack_core.flows import maintenance as maintenance_flow
from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import SelectionPolicy

from memrack_hermes import context_engine as engine_mod
from memrack_hermes.context_engine import (
    ENGINE_NAME,
    MemrackContextEngine,
    bind_context_engine,
)
from memrack_hermes.provider import SessionWmStore

from ._fakes import FakeClient, StubContextEngineABC, hit


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


class FakeBuiltin:
    """Stand-in for the Hermes ContextCompressor (records every delegation)."""

    def __init__(self, **kwargs):
        self.init_kwargs = dict(kwargs)
        self.calls = []
        self.init_calls = 1
        self.last_prompt_tokens = 0
        self.threshold_tokens = 0
        self.context_length = 0
        self.compression_count = 0
        self.should_compress_answer = True
        self.compressed = [{"role": "system", "content": "compacted"}]
        self.raise_on = set()

    def update_from_response(self, usage):
        self.calls.append(("update_from_response", dict(usage)))
        if "update_from_response" in self.raise_on:
            raise RuntimeError("builtin update_from_response failed")

    def should_compress(self, prompt_tokens=None):
        self.calls.append(("should_compress", prompt_tokens))
        if "should_compress" in self.raise_on:
            raise RuntimeError("builtin should_compress failed")
        return self.should_compress_answer

    def compress(self, messages, current_tokens=None, focus_topic=None, force=False, memory_context=""):
        self.calls.append(
            (
                "compress",
                messages,
                {
                    "current_tokens": current_tokens,
                    "focus_topic": focus_topic,
                    "force": force,
                    "memory_context": memory_context,
                },
            )
        )
        if "compress" in self.raise_on:
            raise RuntimeError("builtin compress failed")
        self.compression_count += 1
        return list(self.compressed)

    def update_model(self, **kwargs):
        self.calls.append(("update_model", dict(kwargs)))
        if "update_model" in self.raise_on:
            raise RuntimeError("builtin update_model failed")


def _engine(client=None, *, store=None, config=None, builtin=None, ingest_fn=None, session="s1"):
    client = client if client is not None else FakeClient()
    engine = MemrackContextEngine(
        client,
        store=store,
        config=config,
        session_id=session,
        ingest_fn=ingest_fn,
        builtin=builtin,
    )
    return engine


# ── identity + ABC binding ───────────────────────────────────────────────────


def test_engine_name_and_abc_binding():
    assert ENGINE_NAME == "memrack"
    cls = bind_context_engine(StubContextEngineABC)
    assert issubclass(cls, StubContextEngineABC)
    engine = cls(FakeClient())
    assert isinstance(engine, StubContextEngineABC)
    assert engine.name == "memrack"


def test_engine_token_state_defaults():
    engine = _engine()
    assert engine.last_prompt_tokens == 0
    assert engine.last_completion_tokens == 0
    assert engine.last_total_tokens == 0
    assert engine.threshold_tokens == 0
    assert engine.context_length == 0
    assert engine.compression_count == 0
    assert 0 < engine.threshold_percent <= 1


# ── select_context: tail block from the session WM ───────────────────────────


def test_select_context_returns_none_when_wm_is_empty():
    engine = _engine()
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "hi"}]
    assert engine.select_context(messages) is None


def test_select_context_appends_the_tail_block_at_the_tail():
    store = SessionWmStore()
    store.wm("s1").publish([hit(content="relay listens on 443")], query="relay")
    engine = _engine(store=store)
    messages = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "what about the relay?"},
    ]
    out = engine.select_context(messages)
    assert isinstance(out, list)
    assert out[: len(messages)] == messages  # prefix byte-identical (cache stable)
    assert len(out) == len(messages) + 1
    tail = out[-1]
    assert "relay listens on 443" in tail["content"]
    assert "memrack-context" in tail["content"]
    assert messages == [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": "what about the relay?"},
    ]  # request-only: input list untouched


def test_select_context_respects_the_budget_tokens_argument():
    store = SessionWmStore()
    pins = [
        hit(target=f"t{i}", hid=i, content=f"fact {i} " + "x" * 200)
        for i in range(1, 6)
    ]
    store.wm("s1").publish(pins, query="facts")
    engine = _engine(store=store)

    class PolicyCapture:
        pass

    seen = []
    real_run = context_selection_flow.run

    def spy_run(wm, policy=None):
        seen.append(policy)
        return real_run(wm, policy)

    context_selection_flow.run = spy_run
    try:
        engine.select_context([{"role": "user", "content": "q"}], budget_tokens=42)
    finally:
        context_selection_flow.run = real_run
    assert seen and isinstance(seen[0], SelectionPolicy)
    assert seen[0].budget_tokens == 42


def test_select_context_does_not_double_inject_an_already_prefetched_block():
    store = SessionWmStore()
    wm = store.wm("s1")
    wm.publish([hit(content="relay listens on 443")], query="relay")
    block = context_selection_flow.run(wm)["tail_block"]
    engine = _engine(store=store)
    request = [
        {"role": "system", "content": "sys"},
        {"role": "user", "content": f"question\n<memory-context>\n{block}\n</memory-context>"},
    ]
    assert engine.select_context(request) is None


def test_select_context_error_is_fail_open(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("selection exploded")

    monkeypatch.setattr(context_selection_flow, "run", boom)
    store = SessionWmStore()
    store.wm("s1").publish([hit()], query="relay")
    engine = _engine(store=store)
    assert engine.select_context([{"role": "user", "content": "q"}]) is None


# ── on_turn_complete: observe / ingest via maintenance ───────────────────────


def test_on_turn_complete_runs_maintenance_and_updates_usage():
    store = SessionWmStore()
    engine = _engine(store=store)
    assert store.wm("s1").turn == 0
    result = engine.on_turn_complete(
        [{"role": "user", "content": "hi"}],
        {"prompt_tokens": 120, "completion_tokens": 30, "total_tokens": 150},
    )
    assert result is None
    assert store.wm("s1").turn == 1
    assert engine.last_prompt_tokens == 120
    assert engine.last_completion_tokens == 30
    assert engine.last_total_tokens == 150


def test_on_turn_complete_calls_the_ingest_hook():
    calls = []
    store = SessionWmStore()
    engine = _engine(store=store, ingest_fn=lambda: calls.append("ingested") or {"ok": True})
    engine.on_turn_complete([{"role": "user", "content": "hi"}])
    assert calls == ["ingested"]


def test_on_turn_complete_isolates_ingest_and_maintenance_errors(monkeypatch):
    def boom(*_a, **_kw):
        raise RuntimeError("maintenance exploded")

    monkeypatch.setattr(maintenance_flow, "run", boom)
    engine = _engine(ingest_fn=lambda: (_ for _ in ()).throw(RuntimeError("ingest exploded")))
    assert engine.on_turn_complete([{"role": "user", "content": "hi"}]) is None


# ── update_from_response ─────────────────────────────────────────────────────


def test_update_from_response_tracks_tokens_and_cache_buckets():
    engine = _engine()
    engine.update_from_response(
        {
            "prompt_tokens": 100,
            "completion_tokens": 20,
            "total_tokens": 120,
            "cache_read_tokens": 60,
            "cache_write_tokens": 10,
        }
    )
    assert (engine.last_prompt_tokens, engine.last_completion_tokens) == (100, 20)
    assert engine.last_total_tokens == 120
    status = engine.get_status()
    assert status["cache_read_tokens"] == 60
    assert status["cache_write_tokens"] == 10


def test_update_from_response_delegates_to_the_builtin():
    builtin = FakeBuiltin()
    engine = _engine(builtin=builtin)
    engine.update_from_response({"prompt_tokens": 5, "completion_tokens": 1, "total_tokens": 6})
    assert ["update_from_response" in call[0] for call in builtin.calls] == [True]


# ── should_compress / compress delegation (Form A) ───────────────────────────


def test_should_compress_delegates_to_the_builtin():
    builtin = FakeBuiltin()
    builtin.should_compress_answer = True
    engine = _engine(builtin=builtin)
    assert engine.should_compress(9000) is True
    builtin.should_compress_answer = False
    assert engine.should_compress(9000) is False
    assert builtin.calls[-1] == ("should_compress", 9000)


def test_should_compress_falls_back_to_the_threshold_without_builtin(monkeypatch):
    monkeypatch.setattr(
        engine_mod,
        "_stock_compressor_factory",
        lambda: (_ for _ in ()).throw(ImportError("no host compressor in tests")),
    )
    engine = _engine()
    assert engine.should_compress(100) is False
    engine.update_model("m", 1000)
    assert engine._builtin is None
    engine.threshold_tokens = 750
    assert engine.should_compress(700) is False
    assert engine.should_compress(750) is True
    engine.last_prompt_tokens = 800
    assert engine.should_compress() is True


def test_should_compress_falls_back_when_the_builtin_raises():
    builtin = FakeBuiltin()
    builtin.raise_on.add("should_compress")
    engine = _engine(builtin=builtin)
    engine.threshold_tokens = 100
    assert engine.should_compress(150) is True


def test_compress_delegates_to_the_builtin_and_syncs_counters():
    builtin = FakeBuiltin()
    engine = _engine(builtin=builtin)
    messages = [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}]
    out = engine.compress(messages, current_tokens=500, focus_topic="relay", force=True, memory_context="mem")
    assert out == builtin.compressed
    _name, args, kwargs = builtin.calls[-1]
    assert args == messages
    assert kwargs == {
        "current_tokens": 500,
        "focus_topic": "relay",
        "force": True,
        "memory_context": "mem",
    }
    assert engine.compression_count == 1


def test_compress_is_fail_open_without_builtin_or_on_builtin_error():
    engine = _engine()
    messages = [{"role": "user", "content": "u"}]
    assert engine.compress(messages, 100) == messages
    builtin = FakeBuiltin()
    builtin.raise_on.add("compress")
    engine2 = _engine(builtin=builtin)
    assert engine2.compress(messages, 100) == messages


# ── update_model: lazy builtin construction ──────────────────────────────────


def test_update_model_builds_the_builtin_lazily():
    factories = []
    real_factory = engine_mod._stock_compressor_factory

    def fake_factory():
        def ctor(**kwargs):
            builtin = FakeBuiltin(**kwargs)
            factories.append(builtin)
            return builtin

        return ctor

    engine_mod._stock_compressor_factory = fake_factory
    try:
        engine = _engine()
        assert factories == []  # nothing built in __init__
        engine.update_model(
            model="deepseek",
            context_length=10000,
            base_url="http://127.0.0.1:1",
            api_key="secret",
            provider="nous",
            api_mode="chat",
        )
        assert len(factories) == 1
        assert engine.context_length == 10000
        assert engine.threshold_tokens == int(10000 * engine.threshold_percent)
        assert ("update_model" in factories[0].calls[-1][0])
    finally:
        engine_mod._stock_compressor_factory = real_factory


def test_update_model_uses_the_host_stock_compressor_when_offered():
    built = []
    real_factory = engine_mod._stock_compressor_factory
    engine_mod._stock_compressor_factory = lambda: (_ for _ in ()).throw(
        AssertionError("stock factory must not be called when the host offers one")
    )

    class Host:
        def stock_compressor(self):
            built.append(FakeBuiltin())
            return built[-1]

    try:
        engine = _engine()
        engine.bind_host(Host())
        assert built == []
        engine.update_model("m", 4000)
        assert len(built) == 1
        assert engine._builtin is built[0]
    finally:
        engine_mod._stock_compressor_factory = real_factory


def test_update_model_survives_a_missing_builtin_module(monkeypatch):
    monkeypatch.setattr(
        engine_mod,
        "_stock_compressor_factory",
        lambda: (_ for _ in ()).throw(ImportError("missing builtin module")),
    )
    engine = _engine()
    engine.update_model("m", 8000)
    assert engine.context_length == 8000
    assert engine.threshold_tokens == int(8000 * engine.threshold_percent)
    assert engine._builtin is None


# ── clone_for_agent: cheap clone sharing the client ──────────────────────────


def test_clone_for_agent_shares_client_and_store_with_fresh_state():
    client = FakeClient()
    store = SessionWmStore()
    engine = _engine(client, store=store)
    engine.last_prompt_tokens = 111
    engine.context_length = 5000
    engine.threshold_tokens = 3750
    engine.compression_count = 2

    clone = engine.clone_for_agent()
    assert clone is not engine
    assert clone._client is client
    assert clone._store is store
    assert clone.last_prompt_tokens == 111
    assert clone.context_length == 5000
    assert clone.threshold_tokens == 3750
    assert clone.compression_count == 2
    clone.last_prompt_tokens = 7
    assert engine.last_prompt_tokens == 111
    assert clone._lock is not engine._lock


def test_clone_for_agent_reads_the_same_session_wm():
    store = SessionWmStore()
    store.wm("s1").publish([hit(content="relay listens on 443")], query="relay")
    engine = _engine(store=store)
    clone = engine.clone_for_agent()
    out = clone.select_context([{"role": "user", "content": "q"}])
    assert out and "relay listens on 443" in out[-1]["content"]


# ── status + session hooks + tools ───────────────────────────────────────────


def test_get_status_reports_standard_and_memrack_fields():
    client = FakeClient("daemon", url="http://127.0.0.1:8765")
    store = SessionWmStore()
    store.wm("s1").publish([hit()], query="relay")
    engine = _engine(client, store=store)
    engine.context_length = 1000
    engine.last_prompt_tokens = 250
    engine.threshold_tokens = 750
    status = engine.get_status()
    assert status["last_prompt_tokens"] == 250
    assert status["threshold_tokens"] == 750
    assert status["context_length"] == 1000
    assert status["usage_percent"] == 25.0
    assert status["compression_count"] == 0
    assert status["mode"] == "daemon"
    assert status["wm_pins"] == 1


def test_session_hooks_rebind_and_forget_the_wm():
    store = SessionWmStore()
    engine = _engine(store=store, session="s1")
    store.wm("s1").publish([hit()], query="relay")
    engine.on_session_start("s2", hermes_home="/tmp/x")
    assert engine._session_id == "s2"
    assert store.wm("s2").pinboard.size == 0
    store.wm("s2").publish([hit()], query="relay")
    engine.on_session_end("s2", [])
    assert "s2" not in store.sessions


def test_on_session_reset_zeroes_token_state():
    store = SessionWmStore()
    engine = _engine(store=store)
    engine.last_prompt_tokens = 42
    engine.last_completion_tokens = 4
    engine.last_total_tokens = 46
    engine.compression_count = 3
    engine.on_session_reset()
    assert engine.last_prompt_tokens == 0
    assert engine.last_completion_tokens == 0
    assert engine.last_total_tokens == 0
    assert engine.compression_count == 0


def test_engine_tools_are_not_a_second_tool_surface():
    engine = _engine()
    assert engine.get_tool_schemas() == []
    answer = json.loads(engine.handle_tool_call("memrack_search", {"query": "x"}))
    assert "error" in answer


def test_engine_without_session_has_no_working_memory():
    engine = _engine(session="s1")
    engine.on_session_start("")  # keep the current session (fallback) — then force empty
    engine._session_id = ""
    messages = [{"role": "user", "content": "what about the relay?"}]
    assert engine.select_context(messages) is None
    engine.on_turn_complete(messages)  # degrades, never raises
    stats = engine.stats() if hasattr(engine, "stats") else None
    if stats is not None:
        assert stats.get("wm_enabled") is False and stats.get("wm_pins") == 0
