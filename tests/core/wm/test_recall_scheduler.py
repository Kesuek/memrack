"""tests/core/wm/test_recall_scheduler.py — RecallScheduler contract tests (W2 WM).

Deterministic: the clock is injected (`now=`), the job execution seam is injected
(`run_job=`), so no test waits on real cooldown time.
"""

import threading
import time

import pytest

from memrack_core.kernel import telemetry
from memrack_core.kernel.config import Config, WmConfig, default_config
from memrack_core.wm.recall_scheduler import RecallScheduler


@pytest.fixture(autouse=True)
def _reset_wm_metrics():
    telemetry.reset("wm")
    yield
    telemetry.reset("wm")


class FakeClock:
    """Injectable monotonic clock: tests advance it explicitly."""

    def __init__(self, start: float = 100.0) -> None:
        self._t = float(start)
        self._lock = threading.Lock()

    def __call__(self) -> float:
        with self._lock:
            return self._t

    def advance(self, seconds: float) -> float:
        with self._lock:
            self._t += float(seconds)
            return self._t


def _wait_until(predicate, timeout: float = 5.0) -> bool:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if predicate():
            return True
        time.sleep(0.005)
    return predicate()


def _hit(backend="base-db", target="t1", content="relay port 443"):
    return {"backend": backend, "target": target, "content": content, "score": 0.5}


def _collector():
    calls = []
    lock = threading.Lock()

    def on_result(hits, backend, mode, query):
        with lock:
            calls.append((hits, backend, mode, query))

    return calls, on_result


# --- request / callback / telemetry ------------------------------------------


def test_request_runs_job_on_worker_thread_and_reports_result():
    clock = FakeClock()
    seen = []
    hits = [_hit()]

    def run_job(backend, mode, query, limit, session_id):
        seen.append((backend, mode, query, limit, session_id, threading.current_thread().name))
        return hits

    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=run_job, now=clock)
    try:
        actions = scheduler.request(
            "s1", 0, "relay port", [("base-db", "explicit")], on_result, limit=7
        )
        assert actions == {("base-db", "explicit"): "started"}
        assert _wait_until(lambda: calls)
        assert scheduler.wait_idle(timeout=5.0)
        assert seen[0][:5] == ("base-db", "explicit", "relay port", 7, "s1")
        assert seen[0][5].startswith("wm-recall-")
        assert calls == [(hits, "base-db", "explicit", "relay port")]
        assert telemetry.value("wm.recall.runs") == 1.0
        assert telemetry.value("wm.recall.hits") == 1.0
    finally:
        scheduler.close()


def test_request_limit_defaults_to_config_recall_limit():
    clock = FakeClock()
    seen = []

    def run_job(backend, mode, query, limit, session_id):
        seen.append(limit)
        return [_hit()]

    calls, on_result = _collector()
    scheduler = RecallScheduler(
        Config(wm=WmConfig(recall_limit=3)), run_job=run_job, now=clock
    )
    try:
        scheduler.request("s1", 0, "relay", [("base-db", "explicit")], on_result)
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls)
        assert seen == [3]
    finally:
        scheduler.close()


def test_empty_query_or_candidates_starts_nothing():
    clock = FakeClock()
    seen = []

    def run_job(backend, mode, query, limit, session_id):
        seen.append(query)
        return [_hit()]

    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=run_job, now=clock)
    try:
        assert scheduler.request("s1", 0, "   ", [("base-db", "explicit")], on_result) == {}
        assert scheduler.request("s1", 0, "relay", [], on_result) == {}
        assert scheduler.wait_idle(timeout=2.0)
        assert seen == []
        assert calls == []
        assert telemetry.value("wm.recall.runs") is None
    finally:
        scheduler.close()


# --- single-flight + cooldown -------------------------------------------------


class Gate:
    """Holds one specific job in flight until the test releases it."""

    def __init__(self) -> None:
        self.entered = threading.Event()
        self.release = threading.Event()

    def wait(self) -> None:
        self.entered.set()
        self.release.wait(timeout=10.0)


class JobLog:
    """Recording run_job seam with optional per-query gates."""

    def __init__(self, *, gates=None, result=None, error=None) -> None:
        self.gates = dict(gates or {})
        self.result = result
        self.error = error
        self.calls = []
        self._lock = threading.Lock()

    def __call__(self, backend, mode, query, limit, session_id):
        with self._lock:
            self.calls.append(
                (backend, mode, query, limit, session_id, threading.current_thread().name)
            )
        gate = self.gates.get((backend, query))
        if gate is not None:
            gate.wait()
        if isinstance(self.error, Exception):
            raise self.error
        if callable(self.result):
            return self.result(backend, mode, query)
        if self.result is not None:
            return list(self.result)
        return [_hit(backend=backend, target=f"{backend}:{query}")]

    def queries(self):
        with self._lock:
            return [call[2] for call in self.calls]


def test_single_flight_second_request_waits_in_pending():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        assert scheduler.request(
            "s1", 0, "first", [("base-db", "explicit")], cb1, limit=5
        ) == {("base-db", "explicit"): "started"}
        assert gate.entered.wait(timeout=5.0)
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "pending"}
        mid = scheduler.stats()["backends"]["base-db"]
        assert mid["in_flight"] is True
        assert mid["pending"] == 1
        assert jobs.queries() == ["first"]  # no parallel start
        assert calls1 == [] and calls2 == []
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls1 and calls2)
        assert jobs.queries() == ["first", "second"]
        assert [c[3] for c in calls1] == ["first"]
        assert [c[3] for c in calls2] == ["second"]
        assert len({c[5] for c in jobs.calls}) == 1  # one worker thread per backend
        assert scheduler.stats()["backends"]["base-db"]["runs"] == 2
    finally:
        scheduler.close()


def test_cooldown_blocks_next_start_until_the_clock_has_advanced():
    clock = FakeClock()
    jobs = JobLog()
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "first", [("wiki", "explicit")], cb1, limit=5)
        assert _wait_until(lambda: calls1)
        assert scheduler.wait_idle(timeout=5.0)
        state = scheduler.stats()["backends"]["wiki"]
        assert state["cooldown_s"] == 5.0
        assert state["cooldown_remaining_s"] == 5.0
        # cooldown still running: the next request waits in pending, nothing starts
        assert scheduler.request(
            "s1", 0, "second", [("wiki", "explicit")], cb2, limit=5
        ) == {("wiki", "explicit"): "pending"}
        time.sleep(0.05)
        assert jobs.queries() == ["first"]
        assert scheduler.stats()["backends"]["wiki"]["pending"] == 1
        clock.advance(4.0)
        scheduler.wake()
        time.sleep(0.05)
        assert jobs.queries() == ["first"]  # 1s cooldown left
        clock.advance(1.0)
        scheduler.wake()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls2)
        assert jobs.queries() == ["first", "second"]
        assert scheduler.stats()["backends"]["wiki"]["cooldown_remaining_s"] == 5.0
    finally:
        scheduler.close()


def test_cooldown_zero_starts_pending_job_immediately():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "first", [("base-db", "explicit")], cb1, limit=5)
        assert gate.entered.wait(timeout=5.0)
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "pending"}
        time.sleep(0.05)
        assert jobs.queries() == ["first"]
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls1 and calls2)
        assert jobs.queries() == ["first", "second"]
        assert scheduler.stats()["backends"]["base-db"]["cooldown_remaining_s"] == 0.0
    finally:
        scheduler.close()


# --- queue bound / dedupe / per-backend candidates ---------------------------


def _table_config(table):
    return Config(wm=WmConfig(recall_backends=table))


def test_queue_overflow_evicts_oldest_newest_wins():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    calls3, cb3 = _collector()
    scheduler = RecallScheduler(
        _table_config({"base-db": {"queue": 1, "cooldown_s": 0}}), run_job=jobs, now=clock
    )
    try:
        scheduler.request("s1", 0, "first", [("base-db", "explicit")], cb1, limit=5)
        assert gate.entered.wait(timeout=5.0)
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "pending"}
        assert scheduler.request(
            "s1", 0, "third", [("base-db", "explicit")], cb3, limit=5
        ) == {("base-db", "explicit"): "pending"}
        state = scheduler.stats()["backends"]["base-db"]
        assert state["pending"] == 1
        assert state["evicted"] == 1
        assert state["queue"] == 1
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls1 and calls3)
        assert jobs.queries() == ["first", "third"]
        assert [c[3] for c in calls1] == ["first"]
        assert [c[3] for c in calls3] == ["third"]
        assert calls2 == []  # evicted job never runs, never publishes
        assert scheduler.stats()["backends"]["base-db"]["evicted"] == 1
    finally:
        scheduler.close()


def test_dedupe_skips_identical_backend_query_in_flight_and_pending():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        assert scheduler.request(
            "s1", 0, "first", [("base-db", "explicit")], cb1, limit=5
        ) == {("base-db", "explicit"): "started"}
        assert gate.entered.wait(timeout=5.0)
        assert scheduler.request(
            "s1", 0, "first", [("base-db", "explicit")], cb1, limit=5
        ) == {("base-db", "explicit"): "deduped"}
        assert scheduler.request(
            "s1", 0, "first", [("base-db", "episodic")], cb1, limit=5
        ) == {("base-db", "episodic"): "deduped"}
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "pending"}
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "deduped"}
        state = scheduler.stats()["backends"]["base-db"]
        assert state["pending"] == 1
        assert state["runs"] == 0
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls1 and calls2)
        assert jobs.queries() == ["first", "second"]
        assert [c[3] for c in calls1] == ["first"]
        assert [c[3] for c in calls2] == ["second"]
        # the same query may run again once nothing is in flight/pending
        assert scheduler.request(
            "s1", 0, "first", [("base-db", "explicit")], cb1, limit=5
        ) == {("base-db", "explicit"): "started"}
        assert scheduler.wait_idle(timeout=5.0)
        assert jobs.queries() == ["first", "second", "first"]
    finally:
        scheduler.close()


def test_queue_zero_drops_new_request_while_in_flight_but_accepts_after():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(
        _table_config({"base-db": {"queue": 0, "cooldown_s": 0}}), run_job=jobs, now=clock
    )
    try:
        scheduler.request("s1", 0, "first", [("base-db", "explicit")], cb1, limit=5)
        assert gate.entered.wait(timeout=5.0)
        assert scheduler.request(
            "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "dropped"}
        state = scheduler.stats()["backends"]["base-db"]
        assert state["queue"] == 0
        assert state["pending"] == 0
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls1)
        assert jobs.queries() == ["first"]
        assert calls2 == []
        assert scheduler.request(
            "s1", 0, "third", [("base-db", "explicit")], cb2, limit=5
        ) == {("base-db", "explicit"): "started"}
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls2)
        assert jobs.queries() == ["first", "third"]
        assert [c[3] for c in calls2] == ["third"]
    finally:
        scheduler.close()


def test_two_backends_run_independently_with_their_own_worker_threads():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("wiki", "first"): gate})
    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        actions = scheduler.request(
            "s1", 0, "first",
            [("base-db", "explicit"), ("wiki", "explicit")], on_result, limit=5,
        )
        assert actions == {
            ("base-db", "explicit"): "started",
            ("wiki", "explicit"): "started",
        }
        assert _wait_until(lambda: len(calls) == 1)
        # base-db finished while the gated wiki job is still in flight
        stats = scheduler.stats()
        assert stats["backends"]["wiki"]["in_flight"] is True
        assert stats["backends"]["base-db"]["in_flight"] is False
        assert stats["threads"] == ["wm-recall-base-db", "wm-recall-wiki"]
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: len(calls) == 2)
        got = {(call[1], call[3]) for call in calls}
        assert got == {("base-db", "first"), ("wiki", "first")}
        assert scheduler.stats()["totals"]["runs"] == 2
        assert scheduler.stats()["totals"]["hits"] == 2
    finally:
        scheduler.close()


# --- empty result / errors / epoch guard -------------------------------------


def test_empty_result_publishes_nothing_but_starts_cooldown_and_counts_run():
    clock = FakeClock()
    jobs = JobLog(result=[])
    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "nothing", [("wiki", "explicit")], on_result, limit=5)
        assert scheduler.wait_idle(timeout=5.0)
        assert calls == []
        state = scheduler.stats()["backends"]["wiki"]
        assert state["runs"] == 1
        assert state["hits"] == 0
        assert state["cooldown_remaining_s"] == 5.0  # cooldown runs anyway
        assert telemetry.value("wm.recall.runs") == 1.0
        assert telemetry.value("wm.recall.hits") is None
        assert scheduler.request(
            "s1", 0, "next", [("wiki", "explicit")], on_result, limit=5
        ) == {("wiki", "explicit"): "pending"}
    finally:
        scheduler.close()


def test_error_is_isolated_publishes_nothing_and_starts_cooldown():
    clock = FakeClock()
    jobs = JobLog(error=RuntimeError("backend exploded"))
    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "boom", [("wiki", "explicit")], on_result, limit=5)
        assert scheduler.wait_idle(timeout=5.0)
        assert calls == []
        state = scheduler.stats()["backends"]["wiki"]
        assert state["runs"] == 1
        assert state["errors"] == 1
        assert "RuntimeError: backend exploded" in state["last_error"]
        assert state["cooldown_remaining_s"] == 5.0
        assert telemetry.value("wm.recall.runs") == 1.0
        assert telemetry.value("wm.recall.errors") == 1.0
        assert telemetry.value("wm.recall.hits") is None
        # the worker thread survived the failure: a later job still runs
        jobs.error = None
        clock.advance(5.0)
        assert scheduler.request(
            "s1", 0, "after", [("wiki", "explicit")], on_result, limit=5
        ) == {("wiki", "explicit"): "started"}
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls)
        assert [c[3] for c in calls] == ["after"]
        assert scheduler.stats()["backends"]["wiki"]["runs"] == 2
    finally:
        scheduler.close()


def test_callback_exception_is_isolated_and_counted():
    clock = FakeClock()
    jobs = JobLog()
    seen = []

    def broken_callback(hits, backend, mode, query):
        seen.append(query)
        raise ValueError("callback blew up")

    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "first", [("base-db", "explicit")], broken_callback, limit=5)
        assert scheduler.wait_idle(timeout=5.0)
        assert seen == ["first"]
        state = scheduler.stats()["backends"]["base-db"]
        assert state["errors"] == 1
        assert "ValueError: callback blew up" in state["last_error"]
        assert telemetry.value("wm.recall.errors") == 1.0
        scheduler.request("s1", 0, "second", [("base-db", "explicit")], broken_callback, limit=5)
        assert scheduler.wait_idle(timeout=5.0)
        assert seen == ["first", "second"]
    finally:
        scheduler.close()


def test_epoch_guard_drops_stale_result_and_counts_it():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls, on_result = _collector()
    epoch = {"value": 1}
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        assert scheduler.request(
            "s1", 1, "first", [("base-db", "explicit")], on_result, limit=5,
            epoch_ok=lambda expected: epoch["value"] == expected,
        ) == {("base-db", "explicit"): "started"}
        assert gate.entered.wait(timeout=5.0)
        epoch["value"] = 2  # the session switched/reset while the search ran
        gate.release.set()
        assert scheduler.wait_idle(timeout=5.0)
        assert calls == []
        state = scheduler.stats()["backends"]["base-db"]
        assert state["stale"] == 1
        assert state["runs"] == 1
        assert telemetry.value("wm.recall.stale") == 1.0
        assert telemetry.value("wm.recall.hits") == 1.0  # hits were produced, not published
    finally:
        scheduler.close()


def test_epoch_guard_matching_epoch_delivers_result():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()
    epoch = {"value": 7}
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request(
            "s1", 7, "first", [("base-db", "explicit")], on_result, limit=5,
            epoch_ok=lambda expected: epoch["value"] == expected,
        )
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls)
        assert [c[3] for c in calls] == ["first"]
        assert scheduler.stats()["backends"]["base-db"]["stale"] == 0
        assert telemetry.value("wm.recall.stale") is None
    finally:
        scheduler.close()


def test_without_epoch_guard_results_are_delivered():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 1, "first", [("base-db", "explicit")], on_result, limit=5)
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls)
        assert [c[3] for c in calls] == ["first"]
        assert scheduler.stats()["backends"]["base-db"]["stale"] == 0
    finally:
        scheduler.close()


def test_epoch_guard_exception_drops_the_result_as_stale():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()

    def broken_guard(expected):
        raise RuntimeError("epoch unavailable")

    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request(
            "s1", 1, "first", [("base-db", "explicit")], on_result, limit=5,
            epoch_ok=broken_guard,
        )
        assert scheduler.wait_idle(timeout=5.0)
        assert calls == []
        assert scheduler.stats()["backends"]["base-db"]["stale"] == 1
    finally:
        scheduler.close()


# --- sessions share the scheduler / close / config table ----------------------


def test_two_sessions_share_queue_and_cooldown_but_keep_their_callbacks():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("wiki", "q1"): gate})
    calls_s1, cb_s1 = _collector()
    calls_s2, cb_s2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        assert scheduler.request("s1", 0, "q1", [("wiki", "explicit")], cb_s1, limit=5) == {
            ("wiki", "explicit"): "started"
        }
        assert gate.entered.wait(timeout=5.0)
        # session 2 hits the same global backend: queued, not a second concurrent job
        assert scheduler.request("s2", 0, "q2", [("wiki", "explicit")], cb_s2, limit=5) == {
            ("wiki", "explicit"): "pending"
        }
        gate.release.set()
        assert _wait_until(lambda: calls_s1)
        assert calls_s2 == []
        # the shared cooldown (wiki: 5s) holds q2 back for BOTH sessions
        time.sleep(0.05)
        assert jobs.queries() == ["q1"]
        assert scheduler.stats()["backends"]["wiki"]["pending"] == 1
        clock.advance(5.0)
        scheduler.wake()
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: calls_s2)
        assert [c[3] for c in calls_s1] == ["q1"]
        assert [c[3] for c in calls_s2] == ["q2"]
        stats = scheduler.stats()
        assert list(stats["backends"]) == ["wiki"]  # one shared backend state
        assert stats["backends"]["wiki"]["runs"] == 2
        assert stats["backends"]["wiki"]["hits"] == 2
        assert [c[4] for c in jobs.calls] == ["s1", "s2"]  # session id travels per job
    finally:
        scheduler.close()


def test_close_discards_pending_stops_threads_and_is_idempotent():
    clock = FakeClock()
    gate = Gate()
    jobs = JobLog(gates={("base-db", "first"): gate})
    calls1, cb1 = _collector()
    calls2, cb2 = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    scheduler.request("s1", 0, "first", [("base-db", "explicit")], cb1, limit=5)
    assert gate.entered.wait(timeout=5.0)
    assert scheduler.request(
        "s1", 0, "second", [("base-db", "explicit")], cb2, limit=5
    ) == {("base-db", "explicit"): "pending"}
    res = scheduler.close(timeout=0.05)
    assert res["already_closed"] is False
    assert res["dropped"] == 1
    assert res["alive"] == ["wm-recall-base-db"]  # still inside the gated job
    assert scheduler.stats()["closed"] is True
    # no new work after close
    assert scheduler.request(
        "s1", 0, "third", [("base-db", "explicit")], cb2, limit=5
    ) == {("base-db", "explicit"): "closed"}
    gate.release.set()
    res2 = scheduler.close(timeout=5.0)
    assert res2["already_closed"] is True
    assert res2["alive"] == []
    assert scheduler.stats()["threads"] == []
    assert calls1 == [] and calls2 == []  # late in-flight result is not delivered
    assert jobs.queries() == ["first"]  # the pending job never ran


def test_close_joins_idle_workers_without_leaking_threads():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()
    before = {thread.ident for thread in threading.enumerate()}
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    scheduler.request(
        "s1", 0, "first", [("base-db", "explicit"), ("wiki", "explicit")],
        on_result, limit=5,
    )
    assert scheduler.wait_idle(timeout=5.0)
    assert _wait_until(lambda: len(calls) == 2)
    assert scheduler.stats()["threads"] == ["wm-recall-base-db", "wm-recall-wiki"]
    res = scheduler.close(timeout=5.0)
    assert res["joined"] == 2
    assert res["alive"] == []
    assert scheduler.stats()["threads"] == []
    assert [t.name for t in threading.enumerate() if t.ident not in before] == []
    assert scheduler.close()["already_closed"] is True


def test_default_table_applies_per_backend_and_unknown_backends_use_default():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()
    scheduler = RecallScheduler(default_config(), run_job=jobs, now=clock)
    try:
        scheduler.request(
            "s1", 0, "q",
            [("state-episodic", "explicit"), ("wiki", "explicit"), ("weird-db", "explicit")],
            on_result, limit=5,
        )
        assert scheduler.wait_idle(timeout=5.0)
        assert _wait_until(lambda: len(calls) == 3)
        backends = scheduler.stats()["backends"]
        assert sorted(backends) == ["state-episodic", "weird-db", "wiki"]
        assert backends["state-episodic"]["queue"] == 2
        assert backends["state-episodic"]["cooldown_s"] == 10.0
        assert backends["wiki"]["queue"] == 1
        assert backends["wiki"]["cooldown_s"] == 5.0
        assert backends["weird-db"]["queue"] == 1  # `default` entry
        assert backends["weird-db"]["cooldown_s"] == 10.0
        assert backends["weird-db"]["cooldown_remaining_s"] == 10.0
        assert backends["state-episodic"]["cooldown_remaining_s"] == 10.0
    finally:
        scheduler.close()


def test_scheduler_reads_backends_from_config_mapping_and_explicit_override():
    clock = FakeClock()
    jobs = JobLog()
    calls, on_result = _collector()
    mapping = {
        "wm": {"recall_backends": {"wiki": {"queue": 4, "cooldown_s": 1.5}}, "recall_limit": 6},
    }
    scheduler = RecallScheduler(mapping, run_job=jobs, now=clock)
    try:
        scheduler.request("s1", 0, "q", [("wiki", "explicit")], on_result)
        assert scheduler.wait_idle(timeout=5.0)
        state = scheduler.stats()["backends"]["wiki"]
        assert state["queue"] == 4
        assert state["cooldown_s"] == 1.5
        assert jobs.calls[0][3] == 6  # recall_limit from the mapping
    finally:
        scheduler.close()
    scheduler2 = RecallScheduler(
        default_config(), run_job=jobs, now=clock,
        backends={"vec": {"queue": 0, "cooldown_s": 0.25}},
    )
    try:
        scheduler2.request("s1", 0, "q", [("vec", "explicit")], on_result, limit=5)
        assert scheduler2.wait_idle(timeout=5.0)
        state = scheduler2.stats()["backends"]["vec"]
        assert state["queue"] == 0
        assert state["cooldown_s"] == 0.25
    finally:
        scheduler2.close()


def test_scheduler_requires_a_callable_run_job():
    with pytest.raises(TypeError):
        RecallScheduler(default_config(), run_job=None)


def test_concurrent_requests_keep_single_flight_per_backend():
    lock = threading.Lock()
    active: dict[str, int] = {}
    peak: dict[str, int] = {}
    runs: list[tuple[str, str]] = []

    def run_job(backend, mode, query, limit, session_id):
        with lock:
            active[backend] = active.get(backend, 0) + 1
            peak[backend] = max(peak.get(backend, 0), active[backend])
            runs.append((backend, query))
        time.sleep(0.002)
        with lock:
            active[backend] -= 1
        return [_hit(backend=backend, target=query)]

    scheduler = RecallScheduler(
        _table_config({
            "base-db": {"queue": 32, "cooldown_s": 0},
            "wiki": {"queue": 32, "cooldown_s": 0},
        }),
        run_job=run_job,
    )
    errors: list[BaseException] = []
    calls: list[tuple[str, str]] = []
    calls_lock = threading.Lock()

    def on_result(hits, backend, mode, query):
        with calls_lock:
            calls.append((backend, query))

    def worker(idx):
        try:
            for n in range(15):
                scheduler.request(
                    f"s{idx}", 0, f"q-{idx}-{n}",
                    [("base-db", "explicit"), ("wiki", "explicit")],
                    on_result, limit=5,
                )
        except BaseException as exc:  # pragma: no cover - failure path
            errors.append(exc)

    threads = [threading.Thread(target=worker, args=(i,)) for i in range(4)]
    try:
        for thread in threads:
            thread.start()
        for thread in threads:
            thread.join(timeout=30)
        assert scheduler.wait_idle(timeout=30.0)
        assert errors == []
        assert peak == {"base-db": 1, "wiki": 1}  # single-flight held under load
        assert len(runs) == len(set(runs))  # no query executed twice
        assert len(calls) == len(runs)  # every executed job published exactly once
        assert 0 < len(runs) <= 4 * 15 * 2
        stats = scheduler.stats()
        assert stats["totals"]["runs"] == len(runs)
        assert stats["threads"] == ["wm-recall-base-db", "wm-recall-wiki"]
    finally:
        scheduler.close()
