"""events.py — synchronous in-process event seam: ordered delivery, error isolation, recursion cap."""

from __future__ import annotations

import threading
from dataclasses import dataclass, field
from typing import Any, Callable, ClassVar

from . import telemetry
from .contracts import ScopeKey
from .log import get_logger

WRITE_COMMITTED = "WriteCommitted"
TURN_COMPLETED = "TurnCompleted"
INGEST_ENQUEUED = "IngestEnqueued"
MEMBERSHIP_CHANGED = "MembershipChanged"
EVENT_KINDS: tuple[str, ...] = (WRITE_COMMITTED, TURN_COMPLETED, INGEST_ENQUEUED, MEMBERSHIP_CHANGED)

TYPE_METRIC: dict[str, str] = {
    WRITE_COMMITTED: "write_committed",
    TURN_COMPLETED: "turn_completed",
    INGEST_ENQUEUED: "ingest_enqueued",
    MEMBERSHIP_CHANGED: "membership_changed",
}

_M_EMITTED = "kernel.events.emitted"
_M_ERRORS = "kernel.events.handler_errors"
_M_DROPPED = "kernel.events.dropped"
_MAX_DEPTH = 8

_LOG = get_logger("kernel.events")


def _safe_exc_text(exc: BaseException) -> str:
    try:
        return str(exc)
    except Exception:
        try:
            return f"<{type(exc).__name__}>"
        except Exception:
            return "<unprintable exception>"


def _handler_label(handler: Any) -> str:
    try:
        name = getattr(handler, "__name__", None)
    except Exception:
        name = None
    if isinstance(name, str) and name:
        return name
    try:
        return repr(handler)
    except Exception:
        try:
            return f"<{type(handler).__name__} object>"
        except Exception:
            return "<handler>"


def _count_metric(name: str) -> None:
    try:
        telemetry.counter(name)
    except Exception as exc:
        try:
            _LOG.warning(
                "memrack event telemetry failed for %s: %s: %s",
                name,
                type(exc).__name__,
                _safe_exc_text(exc),
            )
        except Exception:
            pass  # telemetry failure must never abort event delivery


@dataclass(frozen=True)
class WriteCommitted:
    TYPE: ClassVar[str] = WRITE_COMMITTED
    backend: str
    targets: tuple[str, ...] = ()
    kind: str = "explicit"
    scope: ScopeKey = field(default_factory=ScopeKey)
    ts: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "backend": self.backend,
            "targets": list(self.targets),
            "kind": self.kind,
            "scope": self.scope.as_dict(),
        }
        if self.ts is not None:
            out["ts"] = self.ts
        return out


@dataclass(frozen=True)
class TurnCompleted:
    TYPE: ClassVar[str] = TURN_COMPLETED
    scope: ScopeKey = field(default_factory=ScopeKey)
    turn: int = 0
    ts: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "scope": self.scope.as_dict(),
            "turn": self.turn,
        }
        if self.ts is not None:
            out["ts"] = self.ts
        return out


@dataclass(frozen=True)
class IngestEnqueued:
    TYPE: ClassVar[str] = INGEST_ENQUEUED
    job_id: int = 0
    source_ref: str = ""
    backend: str = "vec"
    chunks_total: int = 0
    ts: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "job_id": self.job_id,
            "source_ref": self.source_ref,
            "backend": self.backend,
            "chunks_total": self.chunks_total,
        }
        if self.ts is not None:
            out["ts"] = self.ts
        return out


@dataclass(frozen=True)
class MembershipChanged:
    TYPE: ClassVar[str] = MEMBERSHIP_CHANGED
    rack_hash: str = ""
    added: tuple[str, ...] = ()
    removed: tuple[str, ...] = ()
    ts: str | None = None

    def to_dict(self) -> dict[str, Any]:
        out: dict[str, Any] = {
            "rack_hash": self.rack_hash,
            "added": list(self.added),
            "removed": list(self.removed),
        }
        if self.ts is not None:
            out["ts"] = self.ts
        return out


Event = WriteCommitted | TurnCompleted | IngestEnqueued | MembershipChanged


@dataclass(frozen=True)
class Subscription:
    kind: str
    handler: Callable[[Any], None]
    seq: int
    bus: Any = field(default=None, repr=False, compare=False)

    def close(self) -> bool:
        if self.bus is None:
            return False
        return bool(self.bus.unsubscribe(self.kind, self.handler))


class EventBus:
    handler_errors: int
    dropped: int

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._subs: list[Subscription] = []
        self._seq: int = 0
        self._local = threading.local()
        self.handler_errors = 0
        self.dropped = 0

    def subscribe(self, kind: str, handler: Callable[[Any], None]) -> Subscription:
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        if not callable(handler):
            raise TypeError(f"handler must be callable, got {handler!r}")
        with self._lock:
            self._seq += 1
            sub = Subscription(kind=kind, handler=handler, seq=self._seq, bus=self)
            self._subs.append(sub)
        return sub

    def unsubscribe(self, kind: str, handler: Callable[[Any], None]) -> bool:
        with self._lock:
            for index, sub in enumerate(self._subs):
                if sub.kind == kind and sub.handler == handler:
                    del self._subs[index]
                    return True
        return False

    def emit(self, event: Any) -> int:
        if event is None:
            raise TypeError("event must not be None")
        kind = getattr(event, "TYPE", None)
        if not isinstance(kind, str):
            raise TypeError(f"event must expose a string TYPE attribute, got {event!r}")
        if kind not in EVENT_KINDS:
            raise ValueError(f"unknown event kind {kind!r}")
        depth = getattr(self._local, "depth", 0) + 1
        if depth > _MAX_DEPTH:
            self.dropped += 1
            _count_metric(_M_DROPPED)
            _LOG.error(
                "memrack event %s dropped (recursion depth %d > %d)", kind, depth, _MAX_DEPTH
            )
            return 0
        self._local.depth = depth
        try:
            with self._lock:
                snapshot = [sub for sub in self._subs if sub.kind == kind]
            snapshot.sort(key=lambda sub: sub.seq)
            _count_metric(_M_EMITTED)
            _count_metric("kernel.events." + TYPE_METRIC[kind])
            delivered = 0
            for sub in snapshot:
                try:
                    sub.handler(event)
                except Exception as exc:
                    try:
                        self.handler_errors += 1
                        _count_metric(_M_ERRORS)
                        _LOG.warning(
                            "memrack event %s handler %s failed: %s: %s",
                            kind,
                            _handler_label(sub.handler),
                            type(exc).__name__,
                            _safe_exc_text(exc),
                        )
                    except Exception:
                        pass  # error bookkeeping must never abort delivery
                else:
                    delivered += 1
            return delivered
        finally:
            self._local.depth = depth - 1

    def subscriber_count(self, kind: str | None = None) -> int:
        with self._lock:
            if kind is None:
                return len(self._subs)
            return sum(1 for sub in self._subs if sub.kind == kind)

    def clear(self, kind: str | None = None) -> int:
        with self._lock:
            if kind is None:
                removed = len(self._subs)
                self._subs.clear()
                return removed
            kept = [sub for sub in self._subs if sub.kind != kind]
            removed = len(self._subs) - len(kept)
            self._subs = kept
            return removed


BUS: EventBus = EventBus()


def subscribe(kind: str, handler: Callable[[Any], None]) -> Subscription:
    return BUS.subscribe(kind, handler)


def unsubscribe(kind: str, handler: Callable[[Any], None]) -> bool:
    return BUS.unsubscribe(kind, handler)


def emit(event: Any) -> int:
    return BUS.emit(event)


def subscriber_count(kind: str | None = None) -> int:
    return BUS.subscriber_count(kind)


def clear(kind: str | None = None) -> int:
    return BUS.clear(kind)
