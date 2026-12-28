"""tests/core/flows/test_context_selection.py — context selection flow (L2 flows).

    wm.snapshot() -> wm.select(policy) -> {"tail_block", "selected", "dropped", ...}

Request-only: a selection request never decays, publishes or advances the turn.
"""

import pytest

from memrack_core.flows import context_selection as flow
from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import PIN_FIELDS, SelectionPolicy, estimate_tokens
from memrack_core.wm.ops import WmOps


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    yield
    telemetry.reset("wm")


def _hit(target="t1", *, hid=1, content="relay port 443", score=0.5):
    return {
        "backend": "base-db",
        "kind": "fact",
        "id": hid,
        "content": content,
        "target": target,
        "score": score,
        "rank": 1,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


def _board(*hits):
    wm = WmOps()
    wm.publish(list(hits), query="relay")
    return wm


def test_run_returns_tail_block_and_selected_pins():
    wm = _board(
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", hid=2, content="other content", score=0.4),
    )

    out = flow.run(wm)

    assert out["tail_block"].splitlines() == [
        "- [base-db] relay port 443",
        "- [base-db] other content",
    ]
    assert [p["ref"] for p in out["selected"]] == ["base-db:t1", "base-db:t2"]
    assert set(out["selected"][0]) == set(PIN_FIELDS)
    assert out["dropped"] == []
    assert out["tokens"] == estimate_tokens("relay port 443") + estimate_tokens("other content")
    assert out["budget_tokens"] == SelectionPolicy().budget_tokens
    assert out["hysteresis_skips"] == 0


def test_low_activation_pins_are_dropped_with_the_hysteresis_reason():
    wm = _board(_hit(target="t1", content="relay port 443"))
    for _ in range(7):  # 10 -> 3 activation, below the default enter score 4
        wm.advance_turn()

    out = flow.run(wm)

    assert out["selected"] == []
    assert out["tail_block"] == ""
    assert out["dropped"] == [{"ref": "base-db:t1", "reason": "hysteresis"}]
    assert out["hysteresis_skips"] == 1


def test_policy_budget_drops_pins_with_the_budget_reason():
    wm = _board(
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", hid=2, content="other content", score=0.4),
    )
    policy = SelectionPolicy(budget_tokens=5, max_items=8, hysteresis=False)

    out = flow.run(wm, policy)

    assert [p["ref"] for p in out["selected"]] == ["base-db:t1"]
    assert out["dropped"] == [{"ref": "base-db:t2", "reason": "budget"}]
    assert out["tail_block"] == "- [base-db] relay port 443"
    assert out["budget_tokens"] == 5


def test_policy_max_items_caps_the_selected_pins():
    wm = _board(
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", hid=2, content="other content", score=0.4),
    )

    out = flow.run(wm, SelectionPolicy(max_items=1, hysteresis=False))

    assert [p["ref"] for p in out["selected"]] == ["base-db:t1"]
    assert out["dropped"] == [{"ref": "base-db:t2", "reason": "max_items"}]


def test_selection_is_request_only_and_leaves_history_unchanged():
    wm = _board(
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", hid=2, content="other content", score=0.4),
    )
    before = [(p.ref, p.activation, p.turn) for p in wm.snapshot()]
    turn_before = wm.turn

    first = flow.run(wm)
    second = flow.run(wm)

    after = [(p.ref, p.activation, p.turn) for p in wm.snapshot()]
    assert after == before
    assert wm.turn == turn_before
    assert first == second
    assert telemetry.value("wm.pins.evicted") is None
    assert telemetry.value("wm.pins.refreshed") is None


def test_empty_pinboard_yields_an_empty_section():
    out = flow.run(WmOps())

    assert out["tail_block"] == ""
    assert out["selected"] == []
    assert out["dropped"] == []
    assert out["tokens"] == 0


def test_explicit_policy_overrides_the_wm_default_policy():
    wm = _board(
        _hit(target="t1", content="relay port 443", score=0.9),
        _hit(target="t2", hid=2, content="other content", score=0.4),
    )

    out = flow.run(wm, SelectionPolicy(max_items=1, hysteresis=False))

    assert len(out["selected"]) == 1
    assert [item["reason"] for item in out["dropped"]] == ["max_items"]


def test_run_requires_wm():
    with pytest.raises(TypeError):
        flow.run(None)


def test_run_counts_flow_and_selection_runs():
    wm = _board(_hit(target="t1"))

    flow.run(wm)
    flow.run(wm)

    assert telemetry.value("wm.flows.context_selection.runs") == 2.0
    assert telemetry.value("wm.selection.runs") == 2.0
