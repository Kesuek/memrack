"""tests/core/tools/test_namechain.py — the 64-cap name chain (behavior is norm).

Ported from the monolith's catalog-adapter name-chain tests: every effective
mirrored tool name is bounded by NAME_CAP, deterministic across restarts,
order-free, and a collision fails closed with MirrorNameError.
"""

import hashlib

import pytest

from memrack_core.tools import namechain

_CAP = 64


def test_namecap_is_64():
    assert namechain.NAME_CAP == 64
    assert _CAP == namechain.NAME_CAP


def test_tier1_short_pair_keeps_full_prefix():
    eff = namechain.mirror_tool_name("honcho", "honcho_search")
    assert eff == "memrack__honcho__honcho_search"
    assert len(eff) <= _CAP


def test_tier2_shrinks_prefix_over_cap():
    provider, tool = "p" * 30, "t" * 25
    tier1_len = len("memrack__") + len(provider) + len("__") + len(tool)
    assert tier1_len > _CAP, "sanity: engineered pair must exceed the tier-1 cap"
    eff = namechain.mirror_tool_name(provider, tool)
    assert eff.startswith("mr__"), eff
    assert provider in eff and tool in eff, eff
    tier2_len = len("mr__") + len(provider) + len("__") + len(tool)
    assert tier2_len <= _CAP, "sanity: this pair fits the tier-2 budget"


def test_tier3_hash4_bounded_and_order_free():
    provider, tool = "p" * 40, "t" * 40
    eff = namechain.mirror_tool_name(provider, tool)
    assert len(eff) <= _CAP, eff
    assert eff.startswith("mr__")
    digest_tail = eff.rsplit("__", 1)[-1]
    assert len(digest_tail) == 4, f"the tier-3 tail is hash4: {eff!r}"
    before = namechain.mirror_tool_names(provider, [tool, "small"])
    after = namechain.mirror_tool_names(provider, ["small", tool])
    assert before[tool] == after[tool] == eff


def test_tier3_digest_is_sha256_of_provider_and_tool():
    provider, tool = "prov" * 10, "tool" * 10
    eff = namechain.mirror_tool_name(provider, tool)
    expected = hashlib.sha256(
        f"{provider}\x1f{tool}".encode()
    ).hexdigest()[:4]
    assert eff.endswith(expected)
    assert eff == namechain.mirror_tool_name(provider, tool), "byte-identical repeat"


def test_deterministic_across_restarts():
    first = namechain.mirror_tool_name("honcho", "honcho_search")
    second = namechain.mirror_tool_name("honcho", "honcho_search")
    assert first == second == "memrack__honcho__honcho_search"


def test_none_parts_are_coerced_and_stay_bounded():
    eff = namechain.mirror_tool_name(None, None)
    assert eff == "memrack____"
    long_eff = namechain.mirror_tool_name("x" * 80, None)
    assert len(long_eff) <= _CAP


def test_mirror_tool_names_maps_every_tool():
    mapping = namechain.mirror_tool_names("fakesvc", ["a", "b", None])
    assert set(mapping) == {"a", "b", "None"}
    assert mapping["a"] == "memrack__fakesvc__a"
    assert namechain.mirror_tool_names("fakesvc", None) == {}


def test_uniqueness_law_fails_closed_on_duplicate():
    with pytest.raises(namechain.MirrorNameError):
        namechain.ensure_unique(
            ["mr__same__name", "mr__same__name"], origin="fakeprov tools 1+2"
        )


def test_uniqueness_law_accepts_disjoint_set():
    assert namechain.ensure_unique(
        ["mr__a", "mr__b", "memrack__honcho__q"], origin="fakeprov"
    ) is True


def test_mirror_name_error_is_a_value_error():
    assert issubclass(namechain.MirrorNameError, ValueError)


def test_extract_tool_name_reads_both_schema_shapes():
    wrapped = {"type": "function", "function": {"name": "wrapped"}}
    assert namechain.extract_tool_name(wrapped) == "wrapped"
    assert namechain.extract_tool_name({"name": "flat"}) == "flat"
    assert namechain.extract_tool_name({"function": {}}) is None
    assert namechain.extract_tool_name({}) is None
    assert namechain.extract_tool_name("not-a-mapping") is None


def test_with_tool_name_rewrites_name_and_leaves_the_source_untouched():
    wrapped = {
        "type": "function",
        "function": {"name": "orig", "description": "d", "parameters": {"type": "object"}},
    }
    out = namechain.with_tool_name(wrapped, "memrack__p__orig")
    assert out["function"]["name"] == "memrack__p__orig"
    assert out["function"]["description"] == "d"
    assert out["function"]["parameters"] == {"type": "object"}
    assert wrapped["function"]["name"] == "orig", "rewrite is copy-only"
    flat = {"name": "orig", "description": "d"}
    assert namechain.with_tool_name(flat, "mirrored") == {
        "name": "mirrored",
        "description": "d",
    }
    assert namechain.with_tool_name("nope", "x") == "nope"


# ── LTM docking + catalog proxy use THIS name chain (one error class) ────────


def test_docking_reexports_the_one_mirror_name_error():
    from memrack_core.ltm import docking

    assert docking.MirrorNameError is namechain.MirrorNameError
    assert issubclass(docking.MirrorNameError, ValueError)


def test_docking_helpers_delegate_to_the_tools_name_chain():
    from memrack_core.ltm import docking

    pairs = [("honcho", "honcho_search"), ("p" * 30, "t" * 25), ("p" * 40, "t" * 40)]
    for provider, tool in pairs:
        assert docking._mirror_tool_name(provider, tool) == namechain.mirror_tool_name(
            provider, tool
        )
        assert docking._mirror_tool_names(provider, [tool]) == namechain.mirror_tool_names(
            provider, [tool]
        )
    assert docking._tool_name_of({"function": {"name": "wrapped"}}) == "wrapped"
    assert docking._tool_name_of({"name": "flat"}) == "flat"
    assert docking._tool_name_of({"name": "flat"}) == namechain.extract_tool_name(
        {"name": "flat"}
    )
    with pytest.raises(namechain.MirrorNameError):
        docking._ensure_unique(["mr__same", "mr__same"], origin="delegation test")
    assert docking._ensure_unique(["mr__a", "mr__b"], origin="delegation test") is True
