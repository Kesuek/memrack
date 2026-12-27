"""tests/core/kernel/test_events.py — contract tests for memrack_core.kernel.events."""

import pytest

from memrack_core.kernel import events
from memrack_core.kernel.events import (
    INGEST_ENQUEUED,
    MEMBERSHIP_CHANGED,
    TURN_COMPLETED,
    WRITE_COMMITTED,
    EventBus,
    IngestEnqueued,
    MembershipChanged,
    Subscription,
    TurnCompleted,
    WriteCommitted,
)


def test_subscribe_emit_registration_order():
    bus = EventBus()
    order = []
    for i in range(3):
        bus.subscribe(WRITE_COMMITTED, lambda e, i=i: order.append(i))
    assert bus.emit(WriteCommitted(backend="b")) == 3
    assert order == [0, 1, 2]  # Registrierung Reihenfolge (aufsteigende seq)


def test_emit_only_matching_kind():
    bus = EventBus()
    hits = []
    bus.subscribe(WRITE_COMMITTED, lambda e: hits.append("w"))
    bus.subscribe(TURN_COMPLETED, lambda e: hits.append("t"))
    bus.emit(WriteCommitted(backend="b"))
    assert hits == ["w"]  # nur der passende Kind feuert
    hits.clear()
    bus.emit(TurnCompleted())
    assert hits == ["t"]


def test_unknown_kind_subscribe_rejected():
    bus = EventBus()
    with pytest.raises(ValueError):
        bus.subscribe("Nope", lambda e: None)


def test_emit_rejects_non_event():
    bus = EventBus()
    with pytest.raises(TypeError):
        bus.emit(None)
    with pytest.raises(TypeError):
        bus.emit(object())  # kein TYPE-Attribut

    class Bogus:
        TYPE = "Bogus"

    with pytest.raises(ValueError):
        bus.emit(Bogus())  # unbekannter TYPE


def test_handler_exception_isolated_and_counted(caplog):
    bus = EventBus()
    seen = []

    def boom(e):
        raise RuntimeError("x")

    bus.subscribe(WRITE_COMMITTED, boom)
    bus.subscribe(WRITE_COMMITTED, lambda e: seen.append("after"))
    assert bus.emit(WriteCommitted(backend="b")) == 1  # nur der Nicht-Werfer zählt
    assert seen == ["after"]  # Folgehandler lief trotz Exception
    assert bus.handler_errors == 1
    assert any(r.name == "memrack.kernel.events" for r in caplog.records)


def test_unsubscribe_and_subscription_close():
    bus = EventBus()

    def h(e):
        pass

    sub = bus.subscribe(WRITE_COMMITTED, h)
    assert isinstance(sub, Subscription)
    assert bus.unsubscribe(WRITE_COMMITTED, h) is True
    assert bus.unsubscribe(WRITE_COMMITTED, h) is False  # schon entfernt
    sub2 = bus.subscribe(WRITE_COMMITTED, h)
    assert sub2.close() is True
    assert sub2.close() is False  # idempotent


def test_subscribe_during_emit_not_called_for_current_event():
    bus = EventBus()
    late = []

    def first(e):
        bus.subscribe(WRITE_COMMITTED, lambda e2: late.append("late"))

    bus.subscribe(WRITE_COMMITTED, first)
    bus.emit(WriteCommitted(backend="b"))
    assert late == []  # Snapshot: nicht im laufenden emit
    bus.emit(WriteCommitted(backend="b"))
    assert late == ["late"]  # aber fürs nächste


def test_nested_emit_delivered_immediately():
    bus = EventBus()
    order = []

    def outer(e):
        order.append("outer")
        bus.emit(TurnCompleted())
        order.append("outer-after")

    bus.subscribe(WRITE_COMMITTED, outer)
    bus.subscribe(TURN_COMPLETED, lambda e: order.append("inner"))
    bus.emit(WriteCommitted(backend="b"))
    assert order == ["outer", "inner", "outer-after"]  # sofort zugestellt


def test_nested_emit_depth_limit_drops_and_counts():
    bus = EventBus()

    def recurse(e):
        bus.emit(WriteCommitted(backend="b"))

    bus.subscribe(WRITE_COMMITTED, recurse)
    bus.emit(WriteCommitted(backend="b"))  # darf nicht werfen
    assert bus.dropped >= 1  # Tiefe > 8 verworfen


def test_emit_payload_to_dict_and_scope_dict():
    wc = WriteCommitted(backend="b", targets=("t1", "t2"), kind="curated",
                        ts="2026-12-27T00:00:00.000000Z")
    d = wc.to_dict()
    assert d["backend"] == "b"
    assert d["targets"] == ["t1", "t2"]  # Tuple -> Liste
    assert d["scope"] == {"profile": "default", "client": "hermes", "session": "", "agent": ""}
    assert "ts" in d
    wc2 = WriteCommitted(backend="b")
    assert "ts" not in wc2.to_dict()  # None-Felder weggelassen (design 6.1)
    tc = TurnCompleted(turn=3, ts="2026-12-27T00:00:00.000000Z").to_dict()
    assert tc["turn"] == 3
    ie = IngestEnqueued(job_id=1, source_ref="s", ts="2026-12-27T00:00:00.000000Z").to_dict()
    assert ie["job_id"] == 1 and ie["backend"] == "vec"
    mc = MembershipChanged(rack_hash="h", added=("a",), removed=(),
                           ts="2026-12-27T00:00:00.000000Z").to_dict()
    assert mc["added"] == ["a"] and mc["removed"] == []


def test_emit_increments_telemetry_counters():
    from memrack_core.kernel import telemetry
    bus = EventBus()
    bus.subscribe(WRITE_COMMITTED, lambda e: None)
    before = telemetry.snapshot()["counters"].get("kernel.events.emitted", 0)
    bus.emit(WriteCommitted(backend="b"))
    snap = telemetry.snapshot()
    assert snap["counters"].get("kernel.events.emitted", 0) == before + 1
    assert snap["counters"].get("kernel.events.write_committed", 0) >= 1


def test_clear_and_subscriber_count():
    bus = EventBus()
    bus.subscribe(WRITE_COMMITTED, lambda e: None)
    bus.subscribe(WRITE_COMMITTED, lambda e: None)
    bus.subscribe(TURN_COMPLETED, lambda e: None)
    assert bus.subscriber_count() == 3
    assert bus.subscriber_count(WRITE_COMMITTED) == 2
    assert bus.clear(WRITE_COMMITTED) == 2
    assert bus.subscriber_count(WRITE_COMMITTED) == 0
    assert bus.clear() == 1
    assert bus.subscriber_count() == 0


def test_instance_bus_is_isolated_from_default_bus():
    bus = EventBus()
    assert bus is not events.BUS
    got = []
    bus.subscribe(WRITE_COMMITTED, lambda e: got.append("instance"))
    events.BUS.subscribe(WRITE_COMMITTED, lambda e: got.append("default"))
    bus.emit(WriteCommitted(backend="b"))
    assert got == ["instance"]  # nur der Instanz-Bus feuert
    bus.clear()
    events.BUS.clear(WRITE_COMMITTED)


# --- review r1 regressions ----------------------------------------------------


def test_hostile_handler_exception_and_repr_do_not_break_delivery(caplog):
    bus = EventBus()
    seen = []

    class HostileError(Exception):
        def __str__(self):
            raise RuntimeError("str boom")

    class HostileHandler:
        def __call__(self, event):
            raise HostileError()

        def __repr__(self):
            raise RuntimeError("repr boom")

    bus.subscribe(WRITE_COMMITTED, HostileHandler())
    bus.subscribe(WRITE_COMMITTED, lambda e: seen.append("after"))
    assert bus.emit(WriteCommitted(backend="b")) == 1
    assert seen == ["after"]
    assert bus.handler_errors == 1
    assert any(r.name == "memrack.kernel.events" for r in caplog.records)


def test_telemetry_conflict_does_not_block_event_delivery(caplog):
    from memrack_core.kernel import telemetry

    telemetry.reset("kernel")
    try:
        telemetry.gauge("kernel.events.emitted", 1)
        bus = EventBus()
        seen = []
        bus.subscribe(WRITE_COMMITTED, lambda e: seen.append("ok"))
        assert bus.emit(WriteCommitted(backend="b")) == 1
        assert seen == ["ok"]
        records = [r for r in caplog.records if r.name == "memrack.kernel.events"]
        assert any("telemetry" in r.getMessage() for r in records)
    finally:
        telemetry.reset("kernel")