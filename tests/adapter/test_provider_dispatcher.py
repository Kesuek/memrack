"""tests/adapter/test_provider_dispatcher.py — prefetch over the recall scheduler.

With a client that carries a `RecallScheduler` (embedded and daemon alike),
`prefetch` takes the dispatcher path: one search per question (same session
epoch + query never dispatches twice), immediate section from the current
pinboard, late hits published on arrival. A reset/session switch invalidates
pending results through the WM epoch; shutdown closes the scheduler.
"""

import threading
import time

import pytest

from memrack_core.client import DaemonMemoryClient, LocalMemoryClient
from memrack_core.flows import automatic_recall as automatic_recall_flow
from memrack_core.kernel import telemetry
from memrack_hermes.provider import MemrackMemoryProvider, SessionWmStore

from tests.core.test_client import _Stub

from ._fakes import hit


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    telemetry.reset("ltm")
    yield
    telemetry.reset("wm")
    telemetry.reset("ltm")


def _wait_until(predicate, timeout=5.0):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.01)
    return predicate()


def _local_provider(tmp_path, config=None):
    client = LocalMemoryClient().initialize(tmp_path, config or {})
    return client, MemrackMemoryProvider(config=config, client=client)


def test_prefetch_dispatches_once_and_turn2_renders_arrived_pins(tmp_path):
    client, p = _local_provider(tmp_path)
    calls = []
    started = threading.Event()
    gate = threading.Event()

    def fake_search_backend(backend, mode, query, limit, *, session_id=""):
        calls.append((backend, mode, query, limit, session_id))
        started.set()
        gate.wait(5.0)
        return [hit(content="relay listens on 443")]

    client.search_backend = fake_search_backend
    client.recall_candidates = lambda: [("base-db", "fts")]
    p.initialize("s1")
    try:
        turn1 = p.prefetch("relay", session_id="s1")
        assert turn1 == "", "turn 1 returns before the slow backend answers"
        assert started.wait(2.0), "the scheduler ran the search seam"
        gate.set()
        wm = p._store.wm("s1")
        assert _wait_until(lambda: wm.pinboard.size == 1)
        assert len(calls) == 1

        turn2 = p.prefetch("relay", session_id="s1")
        assert "relay listens on 443" in turn2
        assert len(calls) == 1, "turn 2 starts no new search"
        status = p.recall_status()
        assert status["error"] is None
        assert status["selected"] >= 1
    finally:
        gate.set()
        p.shutdown()
        assert client.recall_scheduler.stats()["closed"] is True
        assert client.recall_scheduler.stats()["threads"] == []


def test_prefetch_uses_dispatcher_path_when_client_has_a_scheduler(tmp_path, monkeypatch):
    client, p = _local_provider(tmp_path)
    calls = []
    real_run = automatic_recall_flow.run

    def spy_run(*args, **kwargs):
        calls.append(kwargs)
        return real_run(*args, **kwargs)

    monkeypatch.setattr(automatic_recall_flow, "run", spy_run)
    p.initialize("s1")
    try:
        p.prefetch("relay", session_id="s1")
        assert len(calls) == 1
        assert calls[0].get("dispatcher") is client.recall_scheduler
        assert "search_fn" not in calls[0]
        assert calls[0].get("candidates") == client.recall_candidates()
    finally:
        p.shutdown()


def test_prefetch_records_dispatched_actions_in_recall_status(tmp_path):
    client, p = _local_provider(tmp_path)
    gate = threading.Event()

    def fake_search_backend(backend, mode, query, limit, *, session_id=""):
        gate.wait(5.0)
        return []

    client.search_backend = fake_search_backend
    client.recall_candidates = lambda: [("base-db", "fts")]
    p.initialize("s1")
    try:
        p.prefetch("relay", session_id="s1")
        status = p.recall_status()
        assert status["error"] is None
        assert status["dispatched"] == 1
    finally:
        gate.set()
        p.shutdown()


def test_reset_and_session_switch_invalidate_pending_recall(tmp_path):
    client, p = _local_provider(tmp_path)
    started = threading.Event()
    gate = threading.Event()

    def fake_search_backend(backend, mode, query, limit, *, session_id=""):
        started.set()
        gate.wait(5.0)
        return [hit(content="late result")]

    client.search_backend = fake_search_backend
    client.recall_candidates = lambda: [("base-db", "fts")]
    p.initialize("s1")
    try:
        old_wm = p._store.wm("s1")
        assert old_wm.epoch == 0
        p.prefetch("relay", session_id="s1")
        assert started.wait(2.0)

        p.on_session_switch("s2")
        assert old_wm.epoch == 1, "forget bumps the old WM epoch"
        gate.set()
        scheduler = client.recall_scheduler
        assert _wait_until(lambda: scheduler.stats()["totals"]["stale"] == 1)
        assert old_wm.snapshot() == []
        assert p._store.wm("s1").snapshot() == [], "the late hit never publishes"
    finally:
        gate.set()
        p.shutdown()


def test_session_switch_clears_the_dispatch_memo(tmp_path):
    client, p = _local_provider(tmp_path)
    calls = []

    def fake_search_backend(backend, mode, query, limit, *, session_id=""):
        calls.append((query, session_id))
        return [hit(content="relay listens on 443")]

    client.search_backend = fake_search_backend
    client.recall_candidates = lambda: [("base-db", "fts")]
    p.initialize("s1")
    try:
        p.prefetch("relay", session_id="s1")
        assert _wait_until(lambda: len(calls) == 1)
        assert _wait_until(lambda: client.recall_scheduler.wait_idle(0.1))
        # new session (new WM, epoch 0) may ask the same question again
        p.on_session_switch("s2")
        p.prefetch("relay", session_id="s2")
        assert _wait_until(lambda: len(calls) == 2)
        assert calls[-1][1] == "s2"
    finally:
        p.shutdown()


def test_session_store_forget_bumps_the_epoch():
    store = SessionWmStore()
    ops = store.wm("s1")
    assert ops.epoch == 0
    assert store.forget("s1") is True
    assert ops.epoch == 1
    assert store.wm("s1").epoch == 0


# --- daemon client: same dispatcher path, search_backend = HTTP --------------


def _daemon_stub(search_requests):
    def status_route(body, headers):
        return 200, {
            "ok": True,
            "rack": {
                "backends": ["base-db"],
                "cards": {
                    "base-db": {
                        "name": "base-db",
                        "modes": ["fts"],
                        "best_for": "atomic facts",
                        "write": True,
                        "built_in": True,
                    }
                },
                "counts": {"backends": 1, "cards": 1},
            },
            "telemetry": {},
        }

    def search_route(body, headers):
        search_requests.append(body)
        return 200, {
            "query": body["query"],
            "mode": body["mode"],
            "backend": body.get("backend"),
            "results": [hit(content="daemon relay hit")],
        }

    return _Stub(
        {
            ("GET", "/v1/status"): status_route,
            ("POST", "/v1/search"): search_route,
        }
    )


def test_daemon_prefetch_dispatches_http_search_once_with_touch_false():
    search_requests = []
    stub = _daemon_stub(search_requests)
    try:
        client = DaemonMemoryClient(stub.url, config={})
        p = MemrackMemoryProvider(config={}, client=client)
        p.initialize("s1")
        try:
            out1 = p.prefetch("relay", session_id="s1")
            assert out1 == ""
            wm = p._store.wm("s1")
            assert _wait_until(lambda: wm.pinboard.size == 1)
            assert len(search_requests) == 1
            body = search_requests[0]
            assert body["backend"] == "base-db"
            assert body["mode"] == "fts"
            assert body["touch"] is False
            assert body["scope"]["session"] == "s1"

            out2 = p.prefetch("relay", session_id="s1")
            assert "daemon relay hit" in out2
            assert len(search_requests) == 1, "turn 2 starts no new HTTP search"
            assert p.recall_status()["error"] is None
        finally:
            p.shutdown()
        assert client.recall_scheduler.stats()["closed"] is True
    finally:
        stub.stop()
