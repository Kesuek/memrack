"""tests/core/ltm/test_executor.py — contract tests for the parallel fan-out (L6)."""

import subprocess
import sys
import threading
import time
from pathlib import Path

import pytest

from memrack_core.ltm.executor import FanOut, fan_out

_REPO_ROOT = Path(__file__).resolve().parents[3]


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


def test_jobs_run_on_daemon_threads():
    seen = []

    def probe():
        seen.append(threading.current_thread().daemon)
        return "ok"

    fan = fan_out(
        [probe, lambda: threading.current_thread().daemon],
        budget_s=2.0,
        max_workers=2,
    )
    assert fan.results[0] == "ok"
    assert seen == [True]
    assert fan.results[1] is True


def test_hung_job_does_not_block_process_exit():
    script = (
        "import threading\n"
        "from memrack_core.ltm.executor import fan_out\n"
        "release = threading.Event()\n"
        "def hung():\n"
        "    release.wait(30)\n"
        "    return 'late'\n"
        "fan = fan_out([hung, lambda: 'quick'], budget_s=0.05, max_workers=2)\n"
        "assert fan.results == [None, 'quick'], fan.results\n"
        "assert len(fan.errors) == 1, fan.errors\n"
        "assert fan.errors[0]['index'] == 0, fan.errors\n"
        "assert fan.errors[0]['timeout'] is True, fan.errors\n"
    )
    started = time.monotonic()
    try:
        proc = subprocess.run(
            [sys.executable, "-c", script],
            cwd=str(_REPO_ROOT),
            capture_output=True,
            text=True,
            timeout=8,
        )
    except subprocess.TimeoutExpired:
        elapsed = time.monotonic() - started
        pytest.fail(
            f"interpreter exit blocked by an abandoned job: alive after {elapsed:.1f}s"
        )
    elapsed = time.monotonic() - started
    assert proc.returncode == 0, proc.stdout + proc.stderr
    assert elapsed < 6.0, f"interpreter exit blocked: {elapsed:.3f}s"


def test_worker_exception_never_prints_a_traceback(capfd):
    def boom():
        raise RuntimeError("quiet boom")

    fan = fan_out([boom, lambda: "ok"], budget_s=2.0)
    captured = capfd.readouterr()
    assert "Traceback" not in captured.err
    assert "quiet boom" not in captured.err
    assert fan.results == [None, "ok"]
    assert [e["error"] for e in fan.errors] == ["RuntimeError: quiet boom"]


def test_worker_system_exit_is_isolated_to_its_slot():
    def quit_job():
        raise SystemExit("bye")

    fan = fan_out([quit_job, lambda: "ok"], budget_s=2.0)
    assert fan.results == [None, "ok"]
    assert len(fan.errors) == 1
    err = fan.errors[0]
    assert err["index"] == 0
    assert err["timeout"] is False
    assert err["error"] == "SystemExit: bye"
