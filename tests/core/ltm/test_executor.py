"""tests/core/ltm/test_executor.py — contract tests for the parallel fan-out (L6)."""

import threading
import time

import pytest

from memrack_core.ltm.executor import FanOut, fan_out


def test_empty_jobs_returns_empty_fanout():
    fan = fan_out([])
    assert isinstance(fan, FanOut)
    assert fan.results == []
    assert fan.errors == []


def test_single_job_result_is_slot_zero():
    fan = fan_out([lambda: "value"])
    assert fan.results == ["value"]
    assert fan.errors == []


def test_results_follow_job_order_not_completion_order():
    order = []

    def slow():
        time.sleep(0.12)
        order.append("slow")
        return "slow"

    def fast():
        order.append("fast")
        return "fast"

    fan = fan_out([slow, fast], budget_s=2.0, max_workers=2)
    assert order == ["fast", "slow"]  # completion order really differed
    assert fan.results == ["slow", "fast"]  # result order is job order
    assert fan.errors == []


def test_error_is_isolated_and_companions_still_deliver():
    def boom():
        raise RuntimeError("fanout exploded")

    fan = fan_out([boom, lambda: "ok"], budget_s=2.0)
    assert fan.results == [None, "ok"]
    assert len(fan.errors) == 1
    err = fan.errors[0]
    assert err["index"] == 0
    assert err["timeout"] is False
    assert err["error"] == "RuntimeError: fanout exploded"


def test_error_entries_are_ordered_by_job_index():
    def boom(tag):
        raise ValueError(tag)

    fan = fan_out(
        [lambda: boom("a"), lambda: "mid", lambda: boom("b")], budget_s=2.0
    )
    assert fan.results == [None, "mid", None]
    assert [e["index"] for e in fan.errors] == [0, 2]
    assert [e["error"] for e in fan.errors] == [
        "ValueError: a",
        "ValueError: b",
    ]


def test_budget_times_out_slow_job_and_keeps_partial_results():
    def slow():
        time.sleep(0.5)
        return "late"

    started = time.monotonic()
    fan = fan_out([slow, lambda: "quick"], budget_s=0.05, max_workers=2)
    elapsed = time.monotonic() - started
    assert elapsed < 0.35, f"budget ignored: {elapsed:.3f}s"
    assert fan.results == [None, "quick"]
    assert len(fan.errors) == 1
    err = fan.errors[0]
    assert err["index"] == 0
    assert err["timeout"] is True
    assert "TimeoutError" in err["error"]
    assert "budget" in err["error"]


def test_budget_is_total_not_per_job():
    def slow():
        time.sleep(0.4)
        return "late"

    started = time.monotonic()
    fan = fan_out([slow, slow, slow], budget_s=0.1, max_workers=3)
    elapsed = time.monotonic() - started
    assert elapsed < 0.4, f"total budget exceeded: {elapsed:.3f}s"
    assert fan.results == [None, None, None]
    assert [e["index"] for e in fan.errors] == [0, 1, 2]
    assert all(e["timeout"] for e in fan.errors)


def test_jobs_run_in_parallel_and_beat_serial_time():
    def sleeper():
        time.sleep(0.2)
        return "x"

    started = time.monotonic()
    fan = fan_out([sleeper, sleeper, sleeper, sleeper], budget_s=2.0, max_workers=4)
    elapsed = time.monotonic() - started
    assert fan.results == ["x", "x", "x", "x"]
    assert elapsed < 0.45, f"not parallel: {elapsed:.3f}s (serial ~0.8s)"


def test_max_workers_limits_concurrency():
    lock = threading.Lock()
    active = 0
    peak = 0

    def job():
        nonlocal active, peak
        with lock:
            active += 1
            peak = max(peak, active)
        time.sleep(0.08)
        with lock:
            active -= 1
        return "x"

    fan = fan_out([job for _ in range(6)], budget_s=2.0, max_workers=2)
    assert fan.results == ["x"] * 6
    assert peak <= 2, f"max_workers violated: peak {peak}"


def test_generator_jobs_are_materialized_once():
    calls = []

    def make(i):
        def job():
            calls.append(i)
            return i

        return job

    fan = fan_out((make(i) for i in range(3)), budget_s=2.0, max_workers=2)
    assert fan.results == [0, 1, 2]
    assert sorted(calls) == [0, 1, 2]


def test_invalid_budget_raises():
    with pytest.raises(ValueError):
        fan_out([], budget_s=0)
    with pytest.raises(ValueError):
        fan_out([], budget_s=-1.0)
    with pytest.raises(ValueError):
        fan_out([], budget_s="2")
    with pytest.raises(ValueError):
        fan_out([], budget_s=True)


def test_invalid_max_workers_raises():
    with pytest.raises(ValueError):
        fan_out([], max_workers=0)
    with pytest.raises(ValueError):
        fan_out([], max_workers=-2)
    with pytest.raises(ValueError):
        fan_out([], max_workers="4")
    with pytest.raises(ValueError):
        fan_out([], max_workers=True)


def test_non_callable_job_raises():
    with pytest.raises(ValueError):
        fan_out(["not a job"])
    with pytest.raises(ValueError):
        fan_out([lambda: 1, None])


def test_result_slots_align_with_jobs_length():
    fan = fan_out([lambda: 1, lambda: 2, lambda: 3])
    assert len(fan.results) == 3
    assert fan.results == [1, 2, 3]
