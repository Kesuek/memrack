"""tests/core/kernel/test_telemetry.py — contract tests for memrack_core.kernel.telemetry."""

import json
import threading

import pytest

from memrack_core.kernel.telemetry import METRICS, Metrics, MetricKindError, MetricNameError


def test_counter_accumulates():
    m = Metrics()
    assert m.counter("ltm.hits") == 1.0  # Default n=1
    assert m.counter("ltm.hits") == 2.0
    assert m.counter("ltm.hits", 5) == 7.0  # additive Rückgabe = neuer Stand


def test_gauge_last_value_wins():
    m = Metrics()
    m.gauge("kernel.rack.backends", 4)
    m.gauge("kernel.rack.backends", 2)
    assert m.value("kernel.rack.backends") == 2


def test_observe_ms_summary_stats():
    m = Metrics()
    for ms in (3.0, 20.0, 4.0):
        m.observe_ms("ltm.search.ms", ms)
    t = m.snapshot()["timers"]["ltm.search.ms"]
    assert t["count"] == 3
    assert t["sum"] == 27.0
    assert t["min"] == 3.0
    assert t["max"] == 20.0
    assert t["avg"] == 9.0


def test_timer_context_manager_records_even_on_exception():
    m = Metrics()
    with pytest.raises(RuntimeError):
        with m.timer("ltm.timer.ms") as h:
            raise RuntimeError("boom")
    assert h.elapsed_ms >= 0
    assert m.snapshot()["timers"]["ltm.timer.ms"]["count"] == 1


def test_snapshot_structure_sorted_and_copy():
    m = Metrics()
    m.counter("ltm.z", 1)
    m.counter("ltm.a", 1)
    m.gauge("kernel.g", 1)
    m.observe_ms("wm.t.ms", 1.0)
    snap = m.snapshot()
    assert snap["schema"] == 1
    assert set(snap) == {"schema", "counters", "gauges", "timers"}
    assert list(snap["counters"]) == sorted(snap["counters"])  # sortierte Keys
    assert list(snap["gauges"]) == sorted(snap["gauges"])
    assert list(snap["timers"]) == sorted(snap["timers"])
    snap["counters"]["ltm.z"] = 999  # Kopie mutieren
    assert m.value("ltm.z") == 1  # Registry unberührt (tiefe Kopie)


def test_reset_all_and_prefix():
    m = Metrics()
    m.counter("ltm.a", 1)
    m.counter("wm.b", 1)
    m.reset("ltm")
    assert m.value("ltm.a") is None
    assert m.value("wm.b") == 1  # wm bleibt
    with pytest.raises(ValueError):
        m.reset("nope")
    m.reset()
    assert m.names() == []


def test_invalid_name_rejected():
    m = Metrics()
    for bad in ("foo.bar", "LTM.x", "ltm.", "ltm.A"):
        with pytest.raises(MetricNameError):
            m.counter(bad)


def test_kind_conflict_rejected():
    m = Metrics()
    m.counter("ltm.k", 1)
    with pytest.raises(MetricKindError):
        m.timer("ltm.k")  # counter-Name, jetzt timer -> Art-Konflikt


def test_negative_counter_and_ms_rejected():
    m = Metrics()
    with pytest.raises(ValueError):
        m.counter("ltm.neg", -1)
    with pytest.raises(ValueError):
        m.observe_ms("ltm.neg", -0.5)


def test_thread_safety_concurrent_counters():
    m = Metrics()

    def worker():
        for _ in range(1000):
            m.counter("ltm.concurrent", 1)

    threads = [threading.Thread(target=worker) for _ in range(4)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    assert m.value("ltm.concurrent") == 4000  # kein Verlust


def test_default_metrics_functions_delegate():
    from memrack_core.kernel import telemetry
    assert telemetry.METRICS is METRICS
    telemetry.counter("kernel.delegate", 1)  # Modulfunktion -> Prozess-Default
    assert METRICS.value("kernel.delegate") == 1


# --- review r1 regressions ----------------------------------------------------


def test_non_finite_inputs_rejected_without_mutation():
    m = Metrics()
    for bad in (float("nan"), float("inf"), float("-inf"), 10**400):
        with pytest.raises(ValueError):
            m.counter("ltm.c", bad)
        with pytest.raises(ValueError):
            m.gauge("ltm.g", bad)
        with pytest.raises(ValueError):
            m.observe_ms("ltm.t", bad)
    assert m.names() == []
    snap = m.snapshot()
    assert snap["counters"] == {} and snap["gauges"] == {} and snap["timers"] == {}
    json.dumps(snap, allow_nan=False)
    # finite values still work and produce JSON-safe snapshots
    m.counter("ltm.c", 2)
    m.gauge("ltm.g", 1.5)
    m.observe_ms("ltm.t", 3.0)
    json.dumps(m.snapshot(), allow_nan=False)