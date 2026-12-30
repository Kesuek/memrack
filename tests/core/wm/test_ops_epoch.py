"""tests/core/wm/test_ops_epoch.py — WmOps session epoch (W2 WM recall scheduler).

The epoch is the scheduler publish guard: it starts at 0 and bumps ONLY on a
real session boundary (`bind_scope` / `reset`), never per turn — so late
recall results of the same session still land on the pinboard, while results
of an ended/reset session are discarded.
"""

import pytest

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import ScopeKey
from memrack_core.wm.ops import WmOps


@pytest.fixture(autouse=True)
def _reset_wm_metrics():
    telemetry.reset("wm")
    yield
    telemetry.reset("wm")


def test_epoch_starts_at_zero_and_does_not_bump_through_turns():
    ops = WmOps(scope=ScopeKey(session="s1"))
    assert ops.epoch == 0
    ops.observe("relay port 443")
    ops.publish([{"backend": "base-db", "target": "t1", "content": "relay"}])
    ops.advance_turn()
    ops.select()
    ops.advance_turn()
    assert ops.epoch == 0


def test_reset_bumps_epoch():
    ops = WmOps(scope=ScopeKey(session="s1"))
    ops.reset()
    assert ops.epoch == 1
    ops.reset()
    assert ops.epoch == 2


def test_bind_scope_bumps_epoch():
    ops = WmOps(scope=ScopeKey(session="s1"))
    ops.bind_scope(ScopeKey(session="s2"))
    assert ops.epoch == 1
    ops.bind_scope(ScopeKey(session="s1"))
    assert ops.epoch == 2


# contract lock: the dispatcher flow uses this query prep (same as wm.recall)
def test_prepare_query_combines_text_active_pins_and_last_context():
    ops = WmOps(scope=ScopeKey(session="s1"))
    ops.publish([{"backend": "base-db", "target": "t1", "content": "pin content"}])
    ops.observe("earlier topic")
    ops.observe("current question")
    query = ops.prepare_query("relay")
    assert query.startswith("relay")
    assert "pin content" in query
    assert "earlier topic" in query
