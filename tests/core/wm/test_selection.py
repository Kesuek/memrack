"""tests/core/wm/test_selection.py — WM context selection contract tests."""

from memrack_core.kernel.contracts import (
    Hit,
    Pin,
    SelectionPolicy,
    SelectionResult,
    estimate_tokens,
)
from memrack_core.wm.selection import select


def _pin(ref, activation=10, relevance=0.5, last=0.0, content=None, backend="base-db",
         tokens=2):
    return Pin(
        ref=ref,
        backend=backend,
        content=f"content {ref}" if content is None else content,
        source="fts",
        activation=activation,
        relevance=relevance,
        turn=0,
        tokens=tokens,
    )


def _reasons(result):
    return {d["ref"]: d["reason"] for d in result.dropped}


# --- empty / shape -----------------------------------------------------------


def test_select_empty_returns_empty_result():
    result = select([])
    assert isinstance(result, SelectionResult)
    assert result.selected == []
    assert result.dropped == []
    assert result.tail_block == ""
    assert result.tokens == 0
    assert result.budget_tokens == 300
    assert result.hysteresis_skips == 0
    assert result.deduped == 0
    # None input is tolerated like an empty snapshot
    assert select(None).selected == []


# --- dedupe ------------------------------------------------------------------


def test_dedupe_by_ref_keeps_strongest_and_records_reason():
    weak = _pin("base-db:t1", activation=5, relevance=0.1)
    strong = _pin("base-db:t1", activation=9, relevance=0.2)
    result = select([weak, strong], SelectionPolicy(hysteresis=False))
    assert [p.ref for p in result.selected] == ["base-db:t1"]
    assert result.selected[0].activation == 9  # strongest copy wins
    assert result.deduped == 1
    assert _reasons(result) == {"base-db:t1": "duplicate"}


def test_dedupe_falls_back_to_hit_key_without_ref():
    a = Pin(backend="base-db", content="same text", activation=8, tokens=2)
    b = Pin(backend="base-db", content="same text", activation=5, tokens=2)
    c = Pin(backend="vec", content="same text", activation=8, tokens=2)
    result = select([a, b, c], SelectionPolicy(hysteresis=False))
    # same backend+content collapses, different backend does not
    assert [p.backend for p in result.selected] == ["base-db", "vec"]
    assert result.deduped == 1
    assert result.selected[0].activation == 8


def test_select_accepts_hits_and_dicts():
    hit = Hit(backend="vec", target="chunk-1", content="vec chunk", score=0.9)
    mapping = {
        "ref": "wiki:page", "backend": "wiki", "content": "wiki page",
        "activation": 7, "relevance": 0.4, "tokens": 3,
    }
    result = select([hit, mapping])
    refs = [p.ref for p in result.selected]
    # hit has no activation -> hysteresis drops it (default 4/1); dict enters
    assert refs == ["wiki:page"]
    assert _reasons(result) == {"vec:chunk-1": "hysteresis"}


# --- priority ----------------------------------------------------------------


def test_priority_order_activation_then_relevance_then_ref():
    pins = [
        _pin("base-db:c", activation=6, relevance=0.5),
        _pin("base-db:b", activation=8, relevance=0.5),
        _pin("base-db:a", activation=6, relevance=0.9),
        _pin("base-db:d", activation=6, relevance=0.5),
    ]
    result = select(pins)
    # 8 first; then activation 6 by relevance desc (a), then ref asc (c, d)
    assert [p.ref for p in result.selected] == [
        "base-db:b", "base-db:a", "base-db:c", "base-db:d",
    ]


def test_stable_order_independent_of_input_order():
    pins = [
        _pin("base-db:t3", activation=7, relevance=0.5),
        _pin("base-db:t1", activation=7, relevance=0.5),
        _pin("base-db:t2", activation=7, relevance=0.5),
    ]
    forward = select(pins)
    backward = select(list(reversed(pins)))
    assert [p.ref for p in forward.selected] == [
        "base-db:t1", "base-db:t2", "base-db:t3",
    ]
    assert [p.ref for p in backward.selected] == [p.ref for p in forward.selected]
    assert backward.tail_block == forward.tail_block
    assert backward.dropped == forward.dropped
    assert backward.as_dict() == forward.as_dict()


# --- token budget ------------------------------------------------------------


def test_budget_boundary_is_exact():
    # three pins of 10 tokens each, budget 20 -> exactly two fit
    pins = [
        _pin("base-db:t1", activation=9, tokens=10),
        _pin("base-db:t2", activation=8, tokens=10),
        _pin("base-db:t3", activation=7, tokens=10),
    ]
    result = select(pins, SelectionPolicy(budget_tokens=20))
    assert [p.ref for p in result.selected] == ["base-db:t1", "base-db:t2"]
    assert result.tokens == 20
    assert result.budget_tokens == 20
    assert _reasons(result) == {"base-db:t3": "budget"}


def test_budget_skips_too_large_and_keeps_smaller_pin():
    pins = [
        _pin("base-db:big", activation=9, tokens=15),
        _pin("base-db:small", activation=8, tokens=5),
    ]
    result = select(pins, SelectionPolicy(budget_tokens=10))
    assert [p.ref for p in result.selected] == ["base-db:small"]
    assert _reasons(result) == {"base-db:big": "budget"}
    assert result.tokens == 5


def test_budget_uses_estimate_when_pin_tokens_missing():
    pin = _pin("base-db:t1", activation=9, content="x" * 40, tokens=0)
    result = select([pin], SelectionPolicy(budget_tokens=estimate_tokens("x" * 40)))
    assert [p.ref for p in result.selected] == ["base-db:t1"]
    assert result.tokens == 10
    zero_budget = select([pin], SelectionPolicy(budget_tokens=0))
    assert zero_budget.selected == []
    assert _reasons(zero_budget) == {"base-db:t1": "budget"}


def test_max_items_drops_the_rest_with_reason():
    pins = [_pin(f"base-db:t{i}", activation=10 - i, tokens=1) for i in range(4)]
    result = select(pins, SelectionPolicy(max_items=2, budget_tokens=300))
    assert [p.ref for p in result.selected] == ["base-db:t0", "base-db:t1"]
    assert _reasons(result) == {"base-db:t2": "max_items", "base-db:t3": "max_items"}


# --- hysteresis --------------------------------------------------------------


def test_hysteresis_default_enter_4_keep_1():
    policy = SelectionPolicy()
    assert policy.enter_score == 4 and policy.keep_score == 1
    pins = [
        _pin("base-db:enter", activation=4),
        _pin("base-db:below", activation=3),
    ]
    result = select(pins)
    assert [p.ref for p in result.selected] == ["base-db:enter"]
    assert _reasons(result) == {"base-db:below": "hysteresis"}
    assert result.hysteresis_skips == 1


def test_hysteresis_keeps_previously_selected_between_enter_and_keep():
    pins = [
        _pin("base-db:kept", activation=2),
        _pin("base-db:fresh-low", activation=3),
        _pin("base-db:fresh-enter", activation=4),
    ]
    # no previous selection: only fresh-enter qualifies
    first = select(pins)
    assert [p.ref for p in first.selected] == ["base-db:fresh-enter"]
    assert first.hysteresis_skips == 2
    # kept was selected last round -> stays at activation 2 (>= keep 1)
    second = select(pins, previous=["base-db:kept"])
    assert [p.ref for p in second.selected] == ["base-db:fresh-enter", "base-db:kept"]
    assert second.hysteresis_skips == 1
    assert _reasons(second) == {"base-db:fresh-low": "hysteresis"}
    # previously selected but below keep_score drops out
    third = select(
        [_pin("base-db:kept", activation=1)],
        SelectionPolicy(enter_score=4, keep_score=2),
        previous=["base-db:kept"],
    )
    assert third.selected == []
    assert third.hysteresis_skips == 1


def test_hysteresis_disabled_admits_all_pins():
    pins = [
        _pin("base-db:t1", activation=1),
        _pin("base-db:t2", activation=0),
        _pin("base-db:t3", activation=9),
    ]
    result = select(pins, SelectionPolicy(hysteresis=False))
    assert [p.ref for p in result.selected] == ["base-db:t3", "base-db:t1", "base-db:t2"]
    assert result.hysteresis_skips == 0
    assert result.dropped == []


def test_custom_thresholds_from_policy():
    pins = [_pin("base-db:t1", activation=6), _pin("base-db:t2", activation=5)]
    result = select(pins, SelectionPolicy(enter_score=6, keep_score=3))
    assert [p.ref for p in result.selected] == ["base-db:t1"]
    assert _reasons(result) == {"base-db:t2": "hysteresis"}


# --- dropped reasons / tail block --------------------------------------------


def test_dropped_lists_every_skip_with_reason():
    pins = [
        _pin("base-db:dup", activation=9, relevance=0.1, tokens=5),
        _pin("base-db:dup", activation=5, relevance=0.1, tokens=5),  # duplicate
        _pin("base-db:low", activation=2, tokens=5),                 # hysteresis
        _pin("base-db:big", activation=8, tokens=50),                # budget
        _pin("base-db:ok", activation=7, tokens=5),                  # selected
    ]
    result = select(pins, SelectionPolicy(budget_tokens=10))
    assert [p.ref for p in result.selected] == ["base-db:dup", "base-db:ok"]
    reasons = _reasons(result)
    assert reasons == {
        "base-db:dup": "duplicate",
        "base-db:low": "hysteresis",
        "base-db:big": "budget",
    }
    assert all(set(d) == {"ref", "reason"} for d in result.dropped)
    assert result.deduped == 1
    assert result.hysteresis_skips == 1
    assert result.tokens == 10


def test_tail_block_format_truncates_and_collapses():
    long_pin = _pin(
        "base-db:t1",
        activation=9,
        content="relay   port 443\n  " + "x" * 100,
        backend="base-db",
    )
    short_pin = _pin("vec:t2", activation=8, content="vector hit", backend="vec")
    result = select([long_pin, short_pin], SelectionPolicy(max_snippet_chars=20))
    lines = result.tail_block.split("\n")
    assert len(lines) == 2
    assert lines[0].startswith("- [base-db] relay port 443 ")
    assert "\n" not in lines[0]
    assert len(lines[0]) == len("- [base-db] ") + 20
    assert lines[1] == "- [vec] vector hit"


def test_tail_block_uses_ref_when_content_is_empty():
    pin = _pin("wiki:page", activation=9, content="")
    result = select([pin])
    assert result.tail_block == "- [base-db] wiki:page"
