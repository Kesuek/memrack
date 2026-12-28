"""tests/core/tools/test_mirror.py — the mirror map: names, schemas, dispatch.

The mirror is the ONE seam every surface mirrors provider tools through:
effective <-> original names over the 64-cap chain, rewritten schemas,
dispatch that maps back and rejects the provider's ORIGINAL names, and a
decision law that only mirrors when "mirror" is explicitly recorded.
"""

import pytest

from memrack_core.tools import mirror, namechain

_CAP = 64


def _wrapped(name, *, description="d", parameters=None):
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": parameters if parameters is not None else {"type": "object"},
        },
    }


def _flat(name, *, description="d"):
    return {"name": name, "description": description}


class _FakeProvider:
    """Duck-typed docked provider: two schemas + a recording tool handler."""

    def __init__(self, name="fakesvc", tools=None, *, handle=True):
        self.name = name
        self._tools = list(
            tools
            if tools is not None
            else [_wrapped("fake_1"), _wrapped("fake_2"), _wrapped("fake_3")]
        )
        self.calls = []
        if not handle:
            self.handle_tool_call = None

    def get_tool_schemas(self):
        return list(self._tools)

    def handle_tool_call(self, name, args, **kwargs):
        self.calls.append((name, dict(args or {}), kwargs))
        return {"tool": name}


# ── decision law: only an explicit "mirror" mirrors ──────────────────────────


def test_decision_law_is_fail_closed_by_default():
    assert mirror.mirror_enabled(None) is False
    assert mirror.mirror_enabled("") is False
    assert mirror.mirror_enabled("off") is False
    assert mirror.mirror_enabled(False) is False
    assert mirror.mirror_enabled("yes") is False, "only the word mirror counts"


def test_decision_law_accepts_explicit_mirror():
    assert mirror.mirror_enabled("mirror") is True
    assert mirror.mirror_enabled("  MIRROR ") is True
    assert mirror.mirror_enabled(True) is True


def test_decision_law_constructor_beats_the_card():
    manifest = {"mirror_decision": "off", "mirror_tools": {"a": "b"}}
    assert mirror.mirror_enabled(True, manifest=manifest) is True
    assert mirror.mirror_enabled(False, manifest={"mirror_decision": "mirror"}) is False
    assert mirror.mirror_enabled("off", manifest={"mirror_decision": "mirror"}) is False


def test_decision_law_reads_the_recorded_card():
    assert mirror.mirror_enabled(None, manifest={"mirror_decision": "mirror"}) is True
    assert mirror.mirror_enabled(
        None, manifest={"mirror_decision": "off", "mirror_tools": {"a": "b"}}
    ) is False
    assert mirror.mirror_enabled(
        None, manifest={"mirror_tools": {"fake_1": "memrack__x__y"}}
    ) is True
    assert mirror.mirror_enabled(None, manifest={"mirror_tools": {}}) is False
    assert mirror.mirror_enabled(None, manifest={}) is False
    assert mirror.mirror_enabled(None, manifest="not-a-mapping") is False


# ── mirror_provider_tools: the map + rewritten schemas ───────────────────────


def test_mirror_off_returns_an_empty_map_and_no_schemas():
    provider = _FakeProvider()
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision=None)
    assert isinstance(tool_map, mirror.MirrorMap)
    assert tool_map.enabled is False
    assert tool_map.schemas == []
    assert tool_map.original_to_effective() == {}
    assert tool_map.effective_to_original() == {}
    assert len(tool_map) == 0
    with pytest.raises(KeyError):
        tool_map.dispatch(provider, "memrack__fakesvc__fake_1", {})
    assert provider.calls == [], "an off mirror never dispatches"


def test_mirror_on_builds_the_map_and_rewrites_schemas():
    provider = _FakeProvider()
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    assert tool_map.enabled is True
    assert tool_map.original_to_effective() == {
        "fake_1": "memrack__fakesvc__fake_1",
        "fake_2": "memrack__fakesvc__fake_2",
        "fake_3": "memrack__fakesvc__fake_3",
    }
    assert tool_map.effective_to_original() == {
        "memrack__fakesvc__fake_1": "fake_1",
        "memrack__fakesvc__fake_2": "fake_2",
        "memrack__fakesvc__fake_3": "fake_3",
    }
    names = [schema["function"]["name"] for schema in tool_map.schemas]
    assert names == [
        "memrack__fakesvc__fake_1",
        "memrack__fakesvc__fake_2",
        "memrack__fakesvc__fake_3",
    ]
    assert tool_map.schemas[0]["function"]["description"] == "d"
    assert tool_map.schemas[0]["function"]["parameters"] == {"type": "object"}
    # the provider's own schemas were not touched in place
    assert provider.get_tool_schemas()[0]["function"]["name"] == "fake_1"


def test_mirror_rewrites_the_flat_schema_shape_too():
    provider = _FakeProvider("flatprov", [_flat("flat_tool", description="d")])
    tool_map = mirror.mirror_provider_tools("flatprov", provider, decision="mirror")
    assert tool_map.schemas == [
        {"name": "memrack__flatprov__flat_tool", "description": "d"}
    ]
    assert tool_map.original_name("memrack__flatprov__flat_tool") == "flat_tool"


def test_mirror_map_bounded_names_through_the_whole_set():
    long_tool = "t" * 60
    provider = _FakeProvider(
        "p" * 30, [_wrapped("short"), _wrapped(long_tool), _wrapped("p" * 50)]
    )
    tool_map = mirror.mirror_provider_tools("p" * 30, provider, decision=True)
    effective = tool_map.original_to_effective()
    assert len(effective) == 3
    for name in effective.values():
        assert len(name) <= _CAP, name
        assert name.startswith(("memrack__", "mr__")), name
    assert len(set(effective.values())) == 3, "no silent collapse"


def test_mirror_skips_nameless_schemas():
    provider = _FakeProvider(
        "fakesvc", [_wrapped("fake_1"), {"type": "function"}, {"name": ""}, "junk"]
    )
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    assert tool_map.original_to_effective() == {
        "fake_1": "memrack__fakesvc__fake_1"
    }
    assert len(tool_map.schemas) == 1


def test_mirror_collision_fails_closed_with_mirror_name_error():
    provider = _FakeProvider("fakesvc", [_wrapped("dup"), _wrapped("dup")])
    with pytest.raises(namechain.MirrorNameError):
        mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")


def test_mirror_provider_without_schemas_yields_an_empty_map():
    class _Bare:
        name = "bare"

    tool_map = mirror.mirror_provider_tools("bare", _Bare(), decision="mirror")
    assert tool_map.enabled is True
    assert tool_map.schemas == []
    assert len(tool_map) == 0
    with pytest.raises(KeyError):
        tool_map.dispatch(_Bare(), "memrack__bare__anything", {})


# ── dispatch: effective in, original out, originals rejected ─────────────────


def test_dispatch_maps_the_effective_name_back_to_the_original():
    provider = _FakeProvider()
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    answer = tool_map.dispatch(provider, "memrack__fakesvc__fake_2", {"k": 1})
    assert answer == {"tool": "fake_2"}
    assert provider.calls == [("fake_2", {"k": 1}, {})]


def test_dispatch_rejects_original_and_unknown_names():
    provider = _FakeProvider()
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    with pytest.raises(KeyError):
        tool_map.dispatch(provider, "fake_2", {})   # the original is never a door
    with pytest.raises(KeyError):
        tool_map.dispatch(provider, "memrack__fakesvc__nope", {})
    with pytest.raises(KeyError):
        tool_map.dispatch(provider, "", {})
    assert provider.calls == []


def test_dispatch_requires_a_provider_that_answers_tool_calls():
    provider = _FakeProvider("fakesvc", handle=False)
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    with pytest.raises(KeyError):
        tool_map.dispatch(provider, "memrack__fakesvc__fake_1", {})
    with pytest.raises(KeyError):
        tool_map.dispatch(None, "memrack__fakesvc__fake_1", {})


def test_dispatch_passes_kwargs_through():
    provider = _FakeProvider()
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    tool_map.dispatch(provider, "memrack__fakesvc__fake_1", {"k": 2}, session_id="S")
    assert provider.calls == [("fake_1", {"k": 2}, {"session_id": "S"})]


# ── MirrorMap built by hand (from_schemas / mapping) ─────────────────────────


def test_mirror_map_from_schemas_is_the_same_chain():
    schemas = [_wrapped("alpha"), _flat("beta")]
    tool_map = mirror.MirrorMap.from_schemas("fakesvc", schemas)
    assert tool_map.original_to_effective() == {
        "alpha": "memrack__fakesvc__alpha",
        "beta": "memrack__fakesvc__beta",
    }
    assert [namechain.extract_tool_name(s) for s in tool_map.schemas] == [
        "memrack__fakesvc__alpha",
        "memrack__fakesvc__beta",
    ]


def test_mirror_map_from_schemas_fails_closed_on_duplicates():
    with pytest.raises(namechain.MirrorNameError):
        mirror.MirrorMap.from_schemas("fakesvc", [_wrapped("dup"), _wrapped("dup")])


def test_manual_mirror_map_rejects_a_colliding_mapping():
    with pytest.raises(namechain.MirrorNameError):
        mirror.MirrorMap("fakesvc", {"a": "mr__same", "b": "mr__same"})


def test_rewrite_drops_schemas_off_the_chain():
    tool_map = mirror.MirrorMap("fakesvc", {"known": "memrack__fakesvc__known"})
    rewritten = tool_map.rewrite(
        [_wrapped("known"), _wrapped("stranger"), {"type": "function"}, "junk"]
    )
    assert [s["function"]["name"] for s in rewritten] == [
        "memrack__fakesvc__known"
    ]


def test_effective_name_and_membership_helpers():
    tool_map = mirror.MirrorMap("fakesvc", {"orig": "memrack__fakesvc__orig"})
    assert tool_map.effective_name("orig") == "memrack__fakesvc__orig"
    assert tool_map.effective_name("missing") is None
    assert tool_map.original_name("memrack__fakesvc__orig") == "orig"
    assert tool_map.original_name("orig") is None
    assert "memrack__fakesvc__orig" in tool_map
    assert "orig" not in tool_map
    assert tool_map.enabled is True


# ── the catalog proxy mirrors through THIS module (one map, one law) ─────────


def test_catalog_proxy_imports_the_shared_mirror_and_error_class():
    from memrack_core.ltm.backends import _catalog_proxy as catalog_proxy

    assert catalog_proxy.MirrorNameError is namechain.MirrorNameError
    assert catalog_proxy.mirror is mirror


def test_catalog_proxy_tool_schemas_match_the_mirror_map():
    from memrack_core.ltm.backends import _catalog_proxy as catalog_proxy

    provider = _FakeProvider("fakesvc")
    proxy = catalog_proxy.CatalogProxyBackend(provider=provider, mirror_tools=True)
    tool_map = mirror.mirror_provider_tools("fakesvc", provider, decision="mirror")
    assert proxy.get_tool_schemas() == tool_map.schemas
    assert proxy._mirror_orig == tool_map.original_to_effective()
    assert proxy._mirrors == tool_map.effective_to_original()
    assert isinstance(proxy._mirror_map, mirror.MirrorMap)
