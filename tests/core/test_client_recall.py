"""tests/core/test_client_recall.py — the client recall seam (W2 WM scheduler).

Every MemoryClient exposes `search_backend(backend, mode, query, limit, *,
session_id="") -> list[hits]` (touch=False: recall never writes heat) and a
process-wide `RecallScheduler` per client instance (sessions share it,
pinboards stay per session). `close()` shuts the scheduler down.
"""

import threading

import pytest

from memrack_core.client import (
    ClientClosedError,
    DaemonMemoryClient,
    DegradedMemoryClient,
    LocalMemoryClient,
)
from memrack_core.kernel import telemetry
from memrack_core.ltm.cards import card_for_backend
from memrack_core.wm.recall_scheduler import RecallScheduler

from .test_client import _Stub


@pytest.fixture(autouse=True)
def _reset_metrics():
    telemetry.reset("wm")
    yield
    telemetry.reset("wm")


class FakeBackend:
    def __init__(self, name="base-db", modes=("fts",), *, hits=None, delay=0.0):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}
        self.delay = delay
        self.calls = []
        self.touched = []
        self._event = threading.Event()
        self._event.set()

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k):
        self.calls.append((mode, query, k))
        if self.delay:
            self._event.wait(self.delay)
        return [dict(hit) for hit in self._hits.get(mode, [])]

    def touch(self, ids):
        self.touched.append(list(ids))


class FakeRack:
    def __init__(self, backends):
        self.backends = dict(backends)
        self.cards = {name: card_for_backend(be) for name, be in backends.items()}


def _hit(backend="base-db", target="t1", *, hid=1, content="relay port 443", score=0.5):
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


# --- LocalMemoryClient: search_backend over ltm.search_flow ------------------


def _local_with_rack(tmp_path, backends):
    client = LocalMemoryClient().initialize(tmp_path, {})
    client._rack = FakeRack(backends)
    return client


def test_local_search_backend_targets_one_backend_mode_with_touch_false(tmp_path):
    backend = FakeBackend("base-db", ("fts", "pointers"), hits={"fts": [_hit()]})
    client = _local_with_rack(tmp_path, {"base-db": backend})

    hits = client.search_backend("base-db", "fts", "relay", 3, session_id="s1")

    assert [h["target"] for h in hits] == ["t1"]
    assert backend.calls == [("fts", "relay", 3)]
    assert backend.touched == [], "recall searches never write heat"
    assert client.recall_scheduler is not None


def test_local_search_backend_unknown_backend_is_empty(tmp_path):
    backend = FakeBackend("base-db", ("fts",), hits={"fts": [_hit()]})
    client = _local_with_rack(tmp_path, {"base-db": backend})

    assert client.search_backend("wiki", "fts", "relay", 3) == []
    assert backend.calls == []


# --- RecallScheduler per client ---------------------------------------------


def test_local_client_has_one_scheduler_shared_across_sessions(tmp_path):
    backend = FakeBackend("base-db", ("fts",), hits={"fts": [_hit()]})
    client = _local_with_rack(tmp_path, {"base-db": backend})

    first = client.recall_scheduler
    assert isinstance(first, RecallScheduler)
    assert client.recall_scheduler is first, "one scheduler per client instance"
    try:
        actions_a = first.request(
            "s1", 0, "relay", [("base-db", "fts")], limit=3
        )
        actions_b = first.request(
            "s2", 0, "relay", [("base-db", "fts")], limit=3
        )
        assert actions_a == {("base-db", "fts"): "started"}
        assert actions_b == {("base-db", "fts"): "deduped"}
        assert first.wait_idle(5.0)
        assert first.stats()["backends"]["base-db"]["runs"] == 1
    finally:
        client.close()


def test_local_client_scheduler_uses_configured_recall_backends(tmp_path):
    backend = FakeBackend("base-db", ("fts",), hits={"fts": [_hit()]})
    client = LocalMemoryClient().initialize(
        tmp_path,
        {"wm": {"recall_backends": {"base-db": {"queue": 3, "cooldown_s": 0}}}},
    )
    client._rack = FakeRack({"base-db": backend})
    try:
        scheduler = client.recall_scheduler
        scheduler.request("s1", 0, "relay", [("base-db", "fts")], limit=3)
        assert scheduler.wait_idle(5.0)
        stats = scheduler.stats()["backends"]["base-db"]
        assert stats["queue"] == 3
        assert stats["cooldown_s"] == 0.0
    finally:
        client.close()


def test_local_client_close_shuts_the_scheduler_down(tmp_path):
    backend = FakeBackend("base-db", ("fts",), hits={"fts": [_hit()]}, delay=0.2)
    client = _local_with_rack(tmp_path, {"base-db": backend})
    scheduler = client.recall_scheduler
    scheduler.request("s1", 0, "relay", [("base-db", "fts")], limit=3)
    backend._event.clear()  # keep the worker in flight until close

    client.close()

    assert scheduler.stats()["closed"] is True
    assert scheduler.request("s1", 0, "relay", [("base-db", "fts")]) == {
        ("base-db", "fts"): "closed"
    }
    backend._event.set()
    assert not [
        t for t in threading.enumerate() if t.name.startswith("wm-recall-base-db")
    ], "close joins the scheduler worker"
    with pytest.raises(ClientClosedError):
        client.search_backend("base-db", "fts", "relay", 3)


# --- DaemonMemoryClient: targeted HTTP /v1/search ---------------------------


def _search_stub():
    def search_route(body, headers):
        return 200, {
            "query": body["query"],
            "mode": body["mode"],
            "backend": body.get("backend"),
            "results": [
                {
                    "backend": body.get("backend") or "base-db",
                    "kind": "fact",
                    "id": 1,
                    "content": "relay listens on 443",
                    "target": "base-db:1",
                    "score": 0.9,
                    "rank": 1,
                    "ts": "2026-11-06T01:25:16.123456Z",
                    "hits": 0,
                }
            ],
        }

    return _Stub({("POST", "/v1/search"): search_route})


def test_daemon_search_backend_sends_backend_mode_limit_touch_false():
    stub = _search_stub()
    try:
        client = DaemonMemoryClient(stub.url, config={})
        hits = client.search_backend("wiki", "fts", "relay", 4, session_id="s1")
        assert [h["target"] for h in hits] == ["base-db:1"]
        sent = stub.requests[-1]
        assert (sent["method"], sent["path"]) == ("POST", "/v1/search")
        body = sent["body"]
        assert body["backend"] == "wiki"
        assert body["mode"] == "fts"
        assert body["query"] == "relay"
        assert body["limit"] == 4
        assert body["touch"] is False
        assert body["scope"]["session"] == "s1"
    finally:
        stub.stop()


def test_daemon_search_backend_errors_are_honest_empty_hits():
    stub = _Stub({("POST", "/v1/search"): lambda body, headers: (500, {"error": "boom"})})
    try:
        client = DaemonMemoryClient(stub.url, config={})
        assert client.search_backend("wiki", "fts", "relay", 4) == []
    finally:
        stub.stop()


def test_daemon_client_has_scheduler_and_close_stops_its_threads():
    stub = _Stub({("POST", "/v1/search"): lambda body, headers: (200, {"results": []})})
    try:
        client = DaemonMemoryClient(stub.url, config={})
        scheduler = client.recall_scheduler
        assert isinstance(scheduler, RecallScheduler)
        scheduler.request("s1", 0, "relay", [("base-db", "fts")], limit=3)
        assert scheduler.wait_idle(5.0)
        client.close()
        assert scheduler.stats()["closed"] is True
        assert scheduler.stats()["threads"] == []
    finally:
        stub.stop()


# --- DegradedMemoryClient: honest empty seam ---------------------------------


def test_degraded_client_search_backend_is_honest_empty():
    client = DegradedMemoryClient("http://127.0.0.1:1")
    assert client.search_backend("base-db", "fts", "relay", 3) == []
    assert client.recall_scheduler is None
