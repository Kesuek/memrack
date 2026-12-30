"""tests/core/flows/test_automatic_recall_dispatcher.py — async dispatcher path.

With `dispatcher` the flow prepares the query, asks the global recall scheduler
once (`request(session, epoch, query, candidates, on_result)`), renders the
current pinboard immediately and publishes late results via the callback only
while `wm.epoch == epoch`. Without a dispatcher the synchronous path is
unchanged.
"""

import threading
import time

import pytest

from memrack_core.flows import automatic_recall as flow
from memrack_core.flows.explicit_search import rack_parts
from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import ScopeKey
from memrack_core.ltm.cards import card_for_backend
from memrack_core.wm.ops import WmOps
from memrack_core.wm.recall_scheduler import RecallScheduler


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


class FakeBackend:
    def __init__(self, name="base-db", modes=("fts",), *, hits=None):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k):
        return [dict(hit) for hit in self._hits.get(mode, [])]


class FakeRack:
    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}


def _hit(backend="base-db", target="t1", *, hid=1, content="relay port 443", score=0.9):
    return {
        "backend": backend,
        "kind": "fact",
        "id": hid,
        "content": content,
        "target": target,
        "score": score,
        "rank": 1,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


class FakeDispatcher:
    """Records scheduler.request calls; the test fires the callback by hand."""

    def __init__(self, action="started"):
        self.calls = []
        self.on_result = None
        self.epoch_ok = None
        self.action = action

    def request(
        self,
        session_id,
        epoch_expected,
        query,
        candidates,
        on_result=None,
        *,
        limit=None,
        epoch_ok=None,
    ):
        pairs = list(candidates)
        self.calls.append(
            {
                "session_id": session_id,
                "epoch_expected": epoch_expected,
                "query": query,
                "candidates": pairs,
                "limit": limit,
            }
        )
        self.on_result = on_result
        self.epoch_ok = epoch_ok
        self.session_id = session_id
        self.epoch_expected = epoch_expected
        self.query = query
        return {(backend, mode): self.action for backend, mode in pairs}


def test_dispatcher_returns_immediately_and_requests_once_with_rack_candidates():
    rack = FakeRack(
        {
            "base-db": FakeBackend("base-db", ("fts", "pointers")),
            "wiki": FakeBackend("wiki", ("fts",)),
        }
    )
    wm = WmOps(scope=ScopeKey(session="s1"))
    dispatcher = FakeDispatcher()

    out = flow.run(rack, wm, "where is the relay", dispatcher=dispatcher, limit=4)

    assert len(dispatcher.calls) == 1
    call = dispatcher.calls[0]
    assert call["session_id"] == "s1"
    assert call["epoch_expected"] == 0
    assert call["query"].startswith("where is the relay")
    assert call["candidates"] == [
        ("base-db", "fts"),
        ("base-db", "pointers"),
        ("wiki", "fts"),
    ]
    assert call["limit"] == 4
    assert out["stale"] is False
    assert out["hits"] == []
    assert out["pins"] == []
    assert out["section"] == ""
    assert out["query"] == call["query"]
    assert out["dispatched"] == {
        "base-db:fts": "started",
        "base-db:pointers": "started",
        "wiki:fts": "started",
    }
    assert out["published"] == {"added": 0, "refreshed": 0, "size": 0}


def test_dispatcher_callback_publishes_on_arrival_while_epoch_matches():
    wm = WmOps(scope=ScopeKey(session="s1"))
    dispatcher = FakeDispatcher()
    out = flow.run(None, wm, "relay", dispatcher=dispatcher, candidates=[("base-db", "fts")])

    assert wm.snapshot() == []
    assert dispatcher.epoch_ok(dispatcher.calls[0]["epoch_expected"]) is True

    dispatcher.on_result(
        [_hit(target="wiki-page", content="relay wiki page")],
        "base-db",
        "fts",
        out["query"],
    )

    assert [pin.ref for pin in wm.snapshot()] == ["base-db:wiki-page"]
    assert telemetry.value("wm.flows.automatic_recall.hits") == 1.0
    # Turn 2 renders the new pin from the current pinboard, no new search
    turn2 = flow.run(
        None, wm, "relay", search_fn=lambda query: []
    )
    assert "relay wiki page" in turn2["section"]
    assert [p["ref"] for p in turn2["selected"]] == ["base-db:wiki-page"]


def test_dispatcher_callback_is_discarded_after_epoch_bump():
    wm = WmOps(scope=ScopeKey(session="s1"))
    dispatcher = FakeDispatcher()
    flow.run(None, wm, "relay", dispatcher=dispatcher, candidates=[("base-db", "fts")])
    assert dispatcher.epoch_expected == 0
    wm.reset()  # session boundary: epoch 1
    assert wm.epoch == 1
    assert dispatcher.epoch_ok(0) is False

    dispatcher.on_result([_hit(target="late")], "base-db", "fts", "relay")

    assert wm.snapshot() == []
    assert telemetry.value("wm.flows.automatic_recall.stale") == 1.0


def test_dispatcher_real_scheduler_publishes_late_results_asynchronously():
    gate = threading.Event()
    job_calls = []

    def run_job(backend, mode, query, limit, session_id):
        job_calls.append((backend, mode, query, limit, session_id))
        gate.wait(5.0)
        return [_hit(backend=backend, target="t1", content="late relay hit")]

    scheduler = RecallScheduler(
        {"wm": {"recall_backends": {"base-db": {"queue": 2, "cooldown_s": 0}}}},
        run_job=run_job,
    )
    wm = WmOps(scope=ScopeKey(session="s1"))
    try:
        started = time.monotonic()
        out = flow.run(
            None,
            wm,
            "relay",
            dispatcher=scheduler,
            candidates=[("base-db", "fts")],
            limit=3,
        )
        elapsed = time.monotonic() - started
        assert elapsed < 1.0, "the flow must not wait for the slow backend"
        assert out["dispatched"] == {"base-db:fts": "started"}
        assert wm.snapshot() == []
        deadline = time.monotonic() + 2.0
        while not job_calls and time.monotonic() < deadline:
            time.sleep(0.01)
        assert job_calls and job_calls[0][0:2] == ("base-db", "fts")

        gate.set()
        deadline = time.monotonic() + 5.0
        while not wm.snapshot() and time.monotonic() < deadline:
            time.sleep(0.01)
        assert [pin.ref for pin in wm.snapshot()] == ["base-db:t1"]
        pins = wm.snapshot()
        assert pins[0].content == "late relay hit"
    finally:
        gate.set()
        scheduler.close()


def test_dispatcher_without_candidates_is_a_noop():
    wm = WmOps()
    dispatcher = FakeDispatcher()
    out = flow.run(None, wm, "relay", dispatcher=dispatcher)
    assert dispatcher.calls == []
    assert out["dispatched"] == {}
    assert out["stale"] is False
