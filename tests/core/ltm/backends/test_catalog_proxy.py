"""tests/core/ltm/backends/test_catalog_proxy.py — contract tests for the
catalog proxy backend (mirror-not-rebuild, Hermes-free).

A docked catalog provider is wrapped as a MemrackBackend: the provider object
is duck-typed and all host seams (provider loader, mirror/write decisions)
are injected. Mirrored tool names come from the 64-cap name chain in
`memrack_core.ltm.docking`; there is no second name chain here.
"""

import ast
import importlib.util
import json
import sys
import threading
from pathlib import Path

import pytest

from memrack_core.ltm import docking
from memrack_core.ltm.backends import _catalog_proxy as catalog_proxy
from memrack_core.ltm.backends._catalog_proxy import CatalogProxyBackend
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.conformance import check_backend
from memrack_core.ltm.sdk import MemrackBackend


def _schema(name, description="doubled tool"):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {}},
        },
    }


class FakeProvider:
    """In-process duck double of the Hermes MemoryProvider ABC."""

    plugin_version = "9.9.9"

    def __init__(self, name="fakesvc", *, tools=None, available=True):
        self.name = name
        self._available = available
        self._tools = (
            [_schema("fake_1"), _schema("fake_2"), _schema("fake_3")]
            if tools is None
            else list(tools)
        )
        self.calls = []
        self.initialize_args = None
        self.turns = []
        self.writes = []
        self.session_ends = []
        self.mirrored_calls = []
        self.tool_kwargs = []
        self.schema_calls = 0
        self.tool_handler = None

    def is_available(self):
        return self._available

    def initialize(self, session_id="", **kwargs):
        self.calls.append("initialize")
        self.initialize_args = (session_id, dict(kwargs))

    def shutdown(self):
        self.calls.append("shutdown")

    def get_tool_schemas(self):
        self.schema_calls += 1
        return list(self._tools)

    def handle_tool_call(self, tool_name, args, **kwargs):
        self.calls.append("tool:%s" % tool_name)
        self.mirrored_calls.append((tool_name, dict(args or {})))
        self.tool_kwargs.append(dict(kwargs))
        if self.tool_handler is not None:
            return self.tool_handler(tool_name, args, **kwargs)
        return '{"tool": "%s"}' % tool_name

    def system_prompt_block(self):
        self.calls.append("spb")
        return "FAKE-PROVIDER-BLOCK"

    def prefetch(self, query, *, session_id=""):
        self.calls.append(("prefetch", query, session_id))
        return "FAKE-RECALL"

    def sync_turn(self, user_content, assistant_content, *, session_id=""):
        self.calls.append("sync_turn")
        self.turns.append((user_content, assistant_content, session_id))
        return "turn-synced"

    def on_memory_write(self, action, target, content, metadata=None):
        self.calls.append("write")
        self.writes.append((action, target, content, metadata))
        return {"status": "stored"}

    def on_session_end(self, messages):
        self.calls.append("session_end")
        self.session_ends.append(messages)
        return "session-ended"


class FakePrefetchOnly(FakeProvider):
    def __init__(self, name="quietprov"):
        super().__init__(name, tools=[])


class FakeSilent(FakeProvider):
    def system_prompt_block(self):
        self.calls.append("spb")
        return ""


class FakeColliding(FakeProvider):
    def __init__(self, name="collider"):
        super().__init__(name, tools=[_schema("fake_1"), _schema("fake_1")])


class BareProvider:
    """Provider with a name and availability but without optional hooks."""

    name = "bare"

    def is_available(self):
        return True


@pytest.fixture(autouse=True)
def _reset_provider_loader():
    catalog_proxy.set_provider_loader(None)
    yield
    catalog_proxy.set_provider_loader(None)


# ── surface / card ────────────────────────────────────────────────────────────


def test_surface_class_attributes_and_no_legacy_flags():
    assert CatalogProxyBackend.name == ""
    assert CatalogProxyBackend.best_for == ""
    assert CatalogProxyBackend.limits == ""
    assert CatalogProxyBackend.search_modes == ()
    assert CatalogProxyBackend.built_in is False
    assert not hasattr(CatalogProxyBackend, "writeable")
    assert not hasattr(CatalogProxyBackend, "export")
    proxy = CatalogProxyBackend(provider=FakeProvider("fakesvc"))
    assert isinstance(proxy, MemrackBackend)
    assert isinstance(proxy._lock, type(threading.RLock()))
    assert proxy.name == "fakesvc"
    assert proxy.best_for == "" and proxy.limits == ""
    assert not hasattr(proxy, "writeable")
    assert not hasattr(proxy, "export")


def test_without_card_decision_claims_nothing():
    proxy = CatalogProxyBackend(provider=FakePrefetchOnly("quiet2"))
    assert proxy.card_modes() == ()
    assert proxy.search_modes == ()
    assert proxy.best_for == "" and proxy.limits == ""
    assert proxy._mirror_enabled() is False
    assert proxy._writes_enabled() is False
    assert proxy.get_tool_schemas() == []


# ── decision laws (fail-closed, never guessed) ───────────────────────────────


def test_decision_mirror_law_precedence():
    provider = FakeProvider("fakesvc")
    # undecided -> off
    assert CatalogProxyBackend(provider=provider)._mirror_enabled() is False
    # constructor decision wins over any manifest data
    on = CatalogProxyBackend(provider=provider, mirror_tools=True)
    on.manifest = {"mirror_decision": "off", "mirror_tools": {"a": "b"}}
    assert on._mirror_enabled() is True
    off = CatalogProxyBackend(provider=provider, mirror_tools=False)
    off.manifest = {"mirror_decision": "mirror", "mirror_tools": {"a": "b"}}
    assert off._mirror_enabled() is False
    # manifest mirror_decision ("mirror" / "off")
    via_decision = CatalogProxyBackend(provider=provider)
    via_decision.manifest = {"mirror_decision": "mirror"}
    assert via_decision._mirror_enabled() is True
    via_off = CatalogProxyBackend(provider=provider)
    via_off.manifest = {"mirror_decision": "off", "mirror_tools": {"a": "b"}}
    assert via_off._mirror_enabled() is False
    # decision key beats the mirror_tools mapping either way
    override = CatalogProxyBackend(provider=provider)
    override.manifest = {"mirror_decision": "off", "mirror_tools": {"a": "b"}}
    assert override._mirror_enabled() is False
    # a non-empty mapping IS the recorded decision when no decision key is set
    mapping = CatalogProxyBackend(provider=provider)
    mapping.manifest = {"mirror_tools": {"fake_1": "memrack__fakesvc__fake_1"}}
    assert mapping._mirror_enabled() is True
    # empty / absent mapping stays off
    empty = CatalogProxyBackend(provider=provider)
    empty.manifest = {"mirror_tools": {}}
    assert empty._mirror_enabled() is False


def test_decision_writes_law_precedence():
    provider = FakeProvider("fakesvc")
    assert CatalogProxyBackend(provider=provider)._writes_enabled() is False
    ctor_on = CatalogProxyBackend(provider=provider, forward_writes=True)
    ctor_on.manifest = {"forward_writes": False}
    assert ctor_on._writes_enabled() is True
    ctor_off = CatalogProxyBackend(provider=provider, forward_writes=False)
    ctor_off.manifest = {"forward_writes": True}
    assert ctor_off._writes_enabled() is False
    for value in (True, "true", "yes", "on", "1"):
        proxy = CatalogProxyBackend(provider=provider)
        proxy.manifest = {"forward_writes": value}
        assert proxy._writes_enabled() is True, value
    for value in (False, "false", "off", "", None):
        proxy = CatalogProxyBackend(provider=provider)
        proxy.manifest = {"forward_writes": value}
        assert proxy._writes_enabled() is False, value


def test_available_gate_laws():
    assert CatalogProxyBackend(provider=None)._available() is False
    assert CatalogProxyBackend(provider=FakeProvider("fakesvc"))._available() is True
    assert CatalogProxyBackend(
        provider=FakeProvider("fakesvc", available=False)
    )._available() is False

    class Raising:
        name = "raising"

        def is_available(self):
            raise RuntimeError("gate exploded")

    assert CatalogProxyBackend(provider=Raising())._available() is False

    class NoGate:
        name = "nogate"

    assert CatalogProxyBackend(provider=NoGate())._available() is False


# ── lifecycle pass-through ───────────────────────────────────────────────────


def test_initialize_binds_provider_and_passes_through(tmp_path):
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    proxy.initialize(
        session_id="S1",
        hermes_home=str(tmp_path),
        provider_config={"x": 1},
        agent_context="cli",
    )
    assert fake.initialize_args == (
        "S1",
        {"hermes_home": str(tmp_path), "agent_context": "cli"},
    )
    assert "initialize" in fake.calls
    assert proxy._provider is fake
    assert proxy.name == "fakesvc"
    # the provider keeps its own state; the proxy owns none of it
    assert fake.calls == ["initialize"]


def test_initialize_prefers_explicit_provider_over_loader(tmp_path):
    fake = FakeProvider("fakesvc")
    loader_calls = []

    def loader():
        loader_calls.append(1)
        return FakeProvider("from-loader")

    proxy = CatalogProxyBackend(provider=fake, loader=loader)
    proxy.initialize(session_id="S", hermes_home=str(tmp_path))
    assert loader_calls == []
    assert proxy._provider is fake
    assert proxy.name == "fakesvc"


def test_initialize_uses_loader_once_and_sets_name(tmp_path):
    fake = FakeProvider("loaded")
    loader_calls = []

    def loader():
        loader_calls.append(1)
        return fake

    proxy = CatalogProxyBackend(loader=loader)
    assert proxy.name == ""
    proxy.initialize(session_id="S2", hermes_home=str(tmp_path))
    assert loader_calls == [1]
    assert proxy._provider is fake
    assert proxy.name == "loaded"
    proxy.initialize(session_id="S3", hermes_home=str(tmp_path))
    assert loader_calls == [1], "a bound provider is reused, never re-loaded"
    assert fake.initialize_args[0] == "S3"


def test_initialize_without_provider_degrades_honestly(tmp_path):
    proxy = CatalogProxyBackend()
    assert proxy.initialize(session_id="S", hermes_home=str(tmp_path)) is None
    assert proxy._provider is None
    assert proxy._available() is False
    assert proxy.prefetch("q") == ""
    assert proxy.system_prompt_block() == ""

    def broken_loader():
        raise RuntimeError("provider exploded")

    broken = CatalogProxyBackend(loader=broken_loader)
    assert broken.initialize(session_id="S", hermes_home=str(tmp_path)) is None
    assert broken._provider is None
    assert broken._available() is False

    none_loader = CatalogProxyBackend(loader=lambda: None)
    assert none_loader.initialize(session_id="S", hermes_home=str(tmp_path)) is None
    assert none_loader._provider is None


def test_shutdown_passes_through_and_clears_own_state():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake, mirror_tools=True)
    proxy.initialize(session_id="S")
    assert proxy.get_tool_schemas()
    assert proxy._mirror_orig and proxy._mirrors
    proxy.shutdown()
    assert fake.calls.count("shutdown") == 1
    assert proxy._mirror_orig == {}
    assert proxy._mirrors == {}
    assert proxy._mirror_built is False
    assert proxy._provider is None
    assert proxy._available() is False
    assert proxy.prefetch("q") == ""
    assert proxy.system_prompt_block() == ""

    class BrokenShutdown:
        name = "broken"

        def shutdown(self):
            raise RuntimeError("shutdown exploded")

    broken = CatalogProxyBackend(provider=BrokenShutdown())
    assert broken.shutdown() is None
    assert broken._provider is None


# ── the four channels / hooks ────────────────────────────────────────────────


def test_system_prompt_block_concat_with_origin_header():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    out = proxy.system_prompt_block()
    lines = out.splitlines()
    assert lines[0] == (
        "docked catalog provider: fakesvc — the context below comes from the "
        "provider mirror"
    )
    assert lines[1] == ""
    assert "FAKE-PROVIDER-BLOCK" in out

    assert CatalogProxyBackend(provider=FakeSilent("silent")).system_prompt_block() == ""
    assert CatalogProxyBackend().system_prompt_block() == ""


def test_prefetch_returns_provider_text_or_empty():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    assert proxy.prefetch("q one", session_id="sid7") == "FAKE-RECALL"
    assert ("prefetch", "q one", "sid7") in fake.calls
    assert CatalogProxyBackend().prefetch("q") == ""
    assert CatalogProxyBackend(provider=BareProvider()).prefetch("q") == ""


def test_on_turn_is_gated_by_forward_turns():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    assert proxy.on_turn("u", "a", session_id="s") is None
    assert fake.turns == [], "no forward_turns record -> nothing sent"
    proxy.manifest = {"forward_turns": False}
    assert proxy.on_turn("u", "a", session_id="s") is None
    assert fake.turns == []
    proxy.manifest = {"forward_turns": "off"}
    assert proxy.on_turn("u", "a", session_id="s") is None
    assert fake.turns == []
    proxy.manifest = {"forward_turns": True}
    assert proxy.on_turn("u", "a", session_id="sid7") == "turn-synced"
    assert fake.turns == [("u", "a", "sid7")]
    proxy.manifest = {"forward_turns": "yes"}
    proxy.on_turn("u2", "a2")
    assert fake.turns[-1] == ("u2", "a2", "")


def test_on_session_end_pass_through():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    messages = [{"role": "user", "content": "x"}]
    assert proxy.on_session_end(messages, session_id="s") == "session-ended"
    assert fake.session_ends == [messages]
    assert CatalogProxyBackend().on_session_end(messages) is None


def test_on_memory_write_forward_decision():
    fake = FakeProvider("fakesvc")
    fwd = CatalogProxyBackend(provider=fake, forward_writes=True)
    out = fwd.on_memory_write(
        "add", "memory", "fact one", metadata={"write_origin": "memory"}
    )
    assert out == {"status": "stored"}
    assert fake.writes == [
        ("add", "memory", "fact one", {"write_origin": "memory"})
    ]

    shy = FakeProvider("fakesvc2")
    assert CatalogProxyBackend(provider=shy, forward_writes=False).on_memory_write(
        "add", "memory", "fact two"
    ) is None
    assert CatalogProxyBackend(provider=shy).on_memory_write(
        "add", "memory", "fact three"
    ) is None
    assert shy.writes == [], "undecided or refused forwarding writes nothing"
    # manifest decision enables it as well
    via_manifest = CatalogProxyBackend(provider=shy)
    via_manifest.manifest = {"forward_writes": True}
    via_manifest.on_memory_write("add", "memory", "fact four")
    assert shy.writes[-1] == ("add", "memory", "fact four", None)


def test_missing_provider_or_hooks_are_honest_noops():
    bare = CatalogProxyBackend(provider=BareProvider(), forward_writes=True)
    assert bare.system_prompt_block() == ""
    assert bare.prefetch("q") == ""
    assert bare.on_turn("u", "a") is None
    assert bare.on_session_end([]) is None
    assert bare.on_memory_write("add", "memory", "x") is None
    assert bare.shutdown() is None
    bare.manifest = {"forward_turns": True}
    assert bare.on_turn("u", "a") is None


# ── card honesty / manifest overrides ────────────────────────────────────────


def test_card_modes_manifest_override_and_availability_gate():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    assert proxy.card_modes() == ()
    proxy.manifest = {"search": []}
    assert proxy.card_modes() == ()
    proxy.manifest = {"search": ["fts", "vec"]}
    assert proxy.card_modes() == ("fts", "vec")
    fake._available = False
    assert proxy.card_modes() == (), "dead modes are never promised"


def test_card_from_manifest_overrides_fields():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    proxy.manifest = {
        "name": "fakesvc",
        "provider": "fakesvc",
        "module": "fakesvc.py",
        "draft": True,
        "best_for": "human best_for text",
        "limits": "human limits text",
        "search": ["fts"],
        "mirror_tools": {"fake_1": "memrack__fakesvc__fake_1"},
    }
    card = card_for_backend(proxy)
    assert card.name == "fakesvc"
    assert card.best_for == "human best_for text"
    assert card.limits == "human limits text"
    assert card.modes == ["fts"]
    assert card.mirrored_tools == {"fake_1": "memrack__fakesvc__fake_1"}
    assert card.draft is True
    assert card.pending_confirmation is True
    assert card.origin == "fakesvc.py"
    # an unavailable provider carries no modes; the manifest claim is declared only
    fake._available = False
    card_down = card_for_backend(proxy)
    assert card_down.modes == []
    assert card_down.declared == ["fts"]


def test_proxy_without_provider_passes_conformance(tmp_path):
    proxy = catalog_proxy.from_dock("fakesvc")
    report = check_backend(proxy, tmp_home=tmp_path)
    assert report["ok"] is True, report
    assert any("best_for empty" in w for w in report["warnings"])


# ── name chain (shared helper in docking.py, never a second chain) ──────────


def test_name_chain_tier1_short_pair_keeps_full_prefix():
    mapping = docking._mirror_tool_names("honcho", ["honcho_search"])
    effective = mapping["honcho_search"]
    assert effective == "memrack__honcho__honcho_search"
    assert len(effective) <= 64


def test_name_chain_tier2_shrinks_prefix_over_cap():
    provider, tool = "p" * 30, "t" * 25
    tier1_len = len("memrack__") + len(provider) + len("__") + len(tool)
    assert tier1_len > 64, "sanity: engineered pair exceeds the tier-1 cap"
    effective = docking._mirror_tool_names(provider, [tool])[tool]
    assert effective.startswith("mr__"), effective
    assert provider in effective and tool in effective, effective
    assert len(effective) <= 64, effective


def test_name_chain_tier3_hash4_bounded_and_order_free():
    provider, tool = "p" * 40, "t" * 40
    effective = docking._mirror_tool_names(provider, [tool])[tool]
    assert len(effective) <= 64, effective
    tail = effective.rsplit("__", 1)[-1]
    assert len(tail) == 4, "tier 3 closes on a 4-char digest: %r" % effective
    before = docking._mirror_tool_names(provider, [tool, "small"])[tool]
    after = docking._mirror_tool_names(provider, ["small", tool])[tool]
    assert before == after == effective


def test_name_chain_deterministic_across_calls():
    first = docking._mirror_tool_names("honcho", ["honcho_search"])["honcho_search"]
    second = docking._mirror_tool_names("honcho", ["honcho_search"])["honcho_search"]
    assert first == second == "memrack__honcho__honcho_search"


def test_name_chain_uniqueness_law_fails_closed_on_duplicate():
    with pytest.raises(docking.MirrorNameError):
        docking._ensure_unique(
            ["mr__same__name", "mr__same__name"], origin="fakeprov tools 1+2"
        )
    assert docking._ensure_unique(
        ["mr__a", "mr__b", "memrack__honcho__q"], origin="fakeprov"
    ) is True


def test_tool_name_of_reads_both_schema_shapes():
    assert docking._tool_name_of(_schema("wrapped")) == "wrapped"
    assert docking._tool_name_of({"name": "flat"}) == "flat"
    assert docking._tool_name_of({"function": {}}) is None
    assert docking._tool_name_of({}) is None
    assert docking._tool_name_of("not-a-mapping") is None


# ── Umlenkung ③: tool mirror namespace + dispatch ────────────────────────────


def test_tool_mirror_namespace_and_off_decision():
    fake = FakeProvider("fakesvc")
    on = CatalogProxyBackend(provider=fake, mirror_tools=True)
    schemas = on.get_tool_schemas()
    names = [schema["function"]["name"] for schema in schemas]
    assert names == [
        "memrack__fakesvc__fake_1",
        "memrack__fakesvc__fake_2",
        "memrack__fakesvc__fake_3",
    ]
    assert all(len(name) <= 64 and name.startswith(("memrack__", "mr__")) for name in names)
    assert on.tool_schemas() == schemas, "core-name alias mirrors the same schemas"
    assert schemas[0]["function"]["description"] == "doubled tool"
    assert schemas[0]["function"]["parameters"] == {
        "type": "object",
        "properties": {},
    }
    # no decision on record -> no mirror
    assert CatalogProxyBackend(provider=fake).get_tool_schemas() == []
    # recorded mirror-off decision is honest
    assert CatalogProxyBackend(provider=fake, mirror_tools=False).get_tool_schemas() == []
    # manifest-recorded decision enables the mirror too
    via_manifest = CatalogProxyBackend(provider=fake)
    via_manifest.manifest = {"mirror_decision": "mirror"}
    assert len(via_manifest.get_tool_schemas()) == 3


def test_mirror_rewrites_flat_schema_shape():
    fake = FakeProvider("flatprov", tools=[{"name": "flat_tool", "description": "d"}])
    proxy = CatalogProxyBackend(provider=fake, mirror_tools=True)
    assert proxy.get_tool_schemas() == [
        {"name": "memrack__flatprov__flat_tool", "description": "d"}
    ]


def test_mirror_dispatch_maps_back_and_rejects_originals():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake, mirror_tools=True)
    answer = proxy.handle_tool_call("memrack__fakesvc__fake_2", {"k": 1})
    assert '"tool": "fake_2"' in str(answer)
    assert fake.mirrored_calls == [("fake_2", {"k": 1})]
    assert "tool:fake_2" in fake.calls
    # the old mirrored-call name stays as an alias
    assert proxy.handle_mirrored_call("memrack__fakesvc__fake_2", {"k": 2}) == (
        '{"tool": "fake_2"}'
    )
    with pytest.raises(KeyError):
        proxy.handle_tool_call("fake_2", {})   # the host must not bypass the mirror
    with pytest.raises(KeyError):
        proxy.handle_tool_call("memrack__fakesvc__nope", {})
    # mirror off rejects every name (fail-closed)
    off = CatalogProxyBackend(provider=FakeProvider("fakesvc"), mirror_tools=False)
    with pytest.raises(KeyError):
        off.handle_tool_call("memrack__fakesvc__fake_1", {})


def test_mirror_map_is_lazy_built_once_and_cached():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake, mirror_tools=True)
    proxy.initialize(session_id="S")
    assert fake.schema_calls == 0, "no mirror resolution before first use"
    first = proxy.get_tool_schemas()
    assert len(first) == 3
    assert fake.schema_calls == 2, "first resolve builds the map + rewrites schemas"
    assert proxy._mirror_orig == {
        "fake_1": "memrack__fakesvc__fake_1",
        "fake_2": "memrack__fakesvc__fake_2",
        "fake_3": "memrack__fakesvc__fake_3",
    }
    proxy.handle_tool_call("memrack__fakesvc__fake_1", {})
    assert fake.schema_calls == 2, "dispatch uses the cached mirror map"
    second = proxy.get_tool_schemas()
    assert [s["function"]["name"] for s in second] == [
        s["function"]["name"] for s in first
    ]
    assert fake.schema_calls == 3, "later resolves reuse the cached map"
    proxy.shutdown()
    assert proxy._mirror_built is False


def test_mirror_collision_raises_mirror_name_error():
    assert catalog_proxy.MirrorNameError is docking.MirrorNameError
    proxy = CatalogProxyBackend(provider=FakeColliding("collider"), mirror_tools=True)
    with pytest.raises(docking.MirrorNameError):
        proxy.get_tool_schemas()
    with pytest.raises(docking.MirrorNameError):
        proxy.handle_tool_call("memrack__collider__fake_1", {})
    assert proxy._mirror_built is False
    with pytest.raises(docking.MirrorNameError):
        proxy.get_tool_schemas()   # a refused set stays refused (no silent retry win)


# ── search: card-owned claims + query bridge ─────────────────────────────────


def _search_manifest(**overrides):
    manifest = {
        "name": "fakesvc",
        "provider": "fakesvc",
        "module": "fakesvc.py",
        "draft": True,
        "search": ["fts"],
        "query_bridge": {
            "via": "tool",
            "tool": "recall",
            "query_arg": "query",
            "args": {"scope": "all"},
            "results_key": "results",
            "content_key": "content",
            "kind": "fact",
        },
    }
    manifest.update(overrides)
    return manifest


def test_prefetch_only_claims_no_search_modes():
    fake = FakePrefetchOnly("quiet")
    proxy = CatalogProxyBackend(provider=fake)
    proxy.manifest = {
        "name": "quiet",
        "provider": "quiet",
        "draft": True,
        "search": [],
        "mirror_tools": {},
    }
    assert proxy.card_modes() == ()
    assert proxy.search_modes == ()
    with pytest.raises(ValueError):
        proxy.search("anything", "fts", 5)
    qcap = CatalogProxyBackend(provider=FakeProvider("talky"), query_capable=True)
    assert qcap._dec_query is True
    assert callable(getattr(qcap, "search", None))


def test_search_query_bridge_returns_hits():
    fake = FakeProvider("fakesvc")
    fake.tool_handler = lambda tool, args, **kw: json.dumps(
        {
            "results": [
                {"content": "alpha", "id": 7, "target": "fact:7"},
                "beta",
            ]
        }
    )
    proxy = CatalogProxyBackend(provider=fake)
    proxy.manifest = _search_manifest()
    hits = proxy.search("hello", "fts", 2, session_id="S")
    assert fake.mirrored_calls == [("recall", {"query": "hello", "scope": "all"})]
    assert fake.tool_kwargs == [{"session_id": "S"}]
    assert hits == [
        {
            "backend": "fakesvc",
            "kind": "fact",
            "rank": 1,
            "content": "alpha",
            "id": 7,
            "target": "fact:7",
        },
        {"backend": "fakesvc", "kind": "fact", "rank": 2, "content": "beta"},
    ]
    assert len(proxy.search("hello", "fts", 1)) == 1


def test_search_refuses_missing_claim_bridge_and_provider_errors():
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake)
    proxy.manifest = {"search": ["fts"]}
    with pytest.raises(ValueError) as exc:
        proxy.search("q", "fts", 3)
    assert "query bridge" in str(exc.value)
    proxy.manifest = _search_manifest()
    with pytest.raises(ValueError):
        proxy.search("q", "vec", 3)     # unclaimed mode
    fake._available = False
    with pytest.raises(ValueError):
        proxy.search("q", "fts", 3)     # unavailable provider degrades
    fake._available = True
    fake.tool_handler = lambda tool, args, **kw: json.dumps({"error": "refused by tool"})
    with pytest.raises(ValueError) as exc2:
        proxy.search("q", "fts", 3)
    assert "refused" in str(exc2.value)
    proxy.manifest = _search_manifest(query_bridge={"via": "http"})
    with pytest.raises(ValueError):
        proxy.search("q", "fts", 3)     # a non-tool rail is no bridge
    unbound = CatalogProxyBackend()
    unbound.name = "fakesvc"
    unbound.manifest = _search_manifest()
    with pytest.raises(ValueError):
        unbound.search("q", "fts", 3)


# ── host seam: loader + from_dock + shim resolution ──────────────────────────


def test_provider_loader_seam_set_get_and_type_law():
    assert catalog_proxy.get_provider_loader() is None

    def factory(name):
        return FakeProvider(name)

    assert catalog_proxy.set_provider_loader(factory) is None
    assert catalog_proxy.get_provider_loader() is factory
    with pytest.raises(TypeError):
        catalog_proxy.set_provider_loader(42)
    catalog_proxy.set_provider_loader(None)
    assert catalog_proxy.get_provider_loader() is None


def test_from_dock_binds_registered_provider_loader():
    created = []

    def factory(name):
        created.append(name)
        return FakeProvider(name)

    catalog_proxy.set_provider_loader(factory)
    proxy = catalog_proxy.from_dock("fakesvc")
    assert isinstance(proxy, CatalogProxyBackend)
    assert proxy.name == "fakesvc"
    assert proxy._docked is True
    assert proxy._provider is None
    proxy.initialize(session_id="S1")
    assert created == ["fakesvc"]
    assert proxy._provider is not None and proxy._provider.name == "fakesvc"
    assert proxy.name == "fakesvc"
    assert proxy._provider.initialize_args[0] == "S1"


def test_from_dock_without_loader_degrades_honestly(tmp_path):
    proxy = catalog_proxy.from_dock("fakesvc")
    assert proxy.initialize(session_id="S", hermes_home=str(tmp_path)) is None
    assert proxy._provider is None
    assert proxy._available() is False
    assert proxy.prefetch("q") == ""


def test_write_draft_card_shim_resolves_default_adapter_module(tmp_path):
    assert docking.DEFAULT_ADAPTER_MODULE == (
        "memrack_core.ltm.backends._catalog_proxy"
    )
    fake = FakeProvider("fakesvc")
    report = docking.probe("fakesvc", loader=lambda: fake, hermes_home=str(tmp_path))
    written = docking.write_draft_card(
        "fakesvc",
        report,
        hermes_home=str(tmp_path),
        adapter_path=str(Path(catalog_proxy.__file__)),
    )
    shim_path = Path(written["shim"])
    shim_text = shim_path.read_text(encoding="utf-8")
    assert docking.DEFAULT_ADAPTER_MODULE in shim_text
    assert written["card"]["module"] == "fakesvc.py"
    catalog_proxy.set_provider_loader(
        lambda name: fake if name == "fakesvc" else None
    )
    spec = importlib.util.spec_from_file_location("memrack_test_dock_shim", shim_path)
    shim = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(shim)
    proxy = shim.export_backend()
    assert isinstance(proxy, CatalogProxyBackend)
    assert proxy.name == "fakesvc"
    assert proxy._docked is True
    proxy.initialize(session_id="SHIM", hermes_home=str(tmp_path))
    assert proxy._provider is fake
    assert fake.initialize_args[0] == "SHIM"


def test_export_backend_raises_not_implemented():
    with pytest.raises(NotImplementedError) as exc:
        catalog_proxy.export_backend()
    message = str(exc.value)
    assert "not a dockable backend" in message
    assert "mirror-not-rebuild" in message


# ── conformance over the proxy (only offered capabilities) ───────────────────


def test_proxy_passes_conformance_with_live_provider(tmp_path):
    fake = FakeProvider("fakesvc")
    proxy = CatalogProxyBackend(provider=fake, mirror_tools=True)
    proxy.initialize(session_id="CONF", hermes_home=str(tmp_path), provider_config={})
    report = check_backend(proxy, tmp_home=tmp_path)
    assert report["ok"] is True, report
    # only offered capabilities exist; the contract probes for the others skip
    for name in ("write", "get", "put", "add_source", "ingest_status", "touch"):
        assert not callable(getattr(proxy, name, None)), name


def test_conformance_checks_proxy_mirror_collision_fail_closed(tmp_path):
    proxy = CatalogProxyBackend(provider=FakeColliding("collider"), mirror_tools=True)
    report = check_backend(proxy, tmp_home=tmp_path)
    assert report["ok"] is False, report
    assert any(
        "collision" in str(entry.get("error", "")).lower()
        for entry in report["errors"]
    ), report


# ── import law ───────────────────────────────────────────────────────────────


def test_module_import_law_stdlib_and_core_only():
    import memrack_core.ltm.backends._catalog_proxy as module

    tree = ast.parse(Path(module.__file__).read_text(encoding="utf-8"))
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            tops.update(alias.name.split(".")[0] for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    assert not (tops & {"plugins", "agent", "memrack", "hermes_cli"}), tops
    assert not any(top.startswith("hermes") for top in tops), tops
    allowed = set(sys.stdlib_module_names) | {"memrack_core", "__future__"}
    assert tops <= allowed, tops - allowed
    for node in ast.walk(tree):
        if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id != "print"
