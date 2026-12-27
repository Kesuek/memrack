"""telemetry.py — metric registry (counter/gauge/timer); the dashboard reads snapshot() only."""

from __future__ import annotations

import math
import re
import threading
import time
from typing import Any

NAME_RE: str = r"^(ltm|wm|kernel)\.[a-z0-9_]+(\.[a-z0-9_]+)*$"
PREFIXES: tuple[str, ...] = ("ltm", "wm", "kernel")
SNAPSHOT_SCHEMA: int = 1

_NAME_RE = re.compile(NAME_RE)


class MetricNameError(ValueError):
    """Name verletzt NAME_RE (fail loud)."""


class MetricKindError(ValueError):
    """Name schon als andere Art registriert (counter/gauge/timer)."""


def _finite_number(value: Any, what: str) -> float:
    if isinstance(value, bool) or not isinstance(value, (int, float)):
        raise ValueError(f"{what} must be a number, got {value!r}")
    try:
        number = float(value)
    except (OverflowError, ValueError):
        raise ValueError(f"{what} must be a finite number, got {value!r}") from None
    if not math.isfinite(number):
        raise ValueError(f"{what} must be a finite number, got {value!r}")
    return number


class Metrics:
    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._counters: dict[str, float] = {}
        self._gauges: dict[str, float] = {}
        self._timers: dict[str, dict[str, float]] = {}
        self._kinds: dict[str, str] = {}

    def _check_name(self, name: str) -> str:
        if not isinstance(name, str) or _NAME_RE.fullmatch(name) is None:
            raise MetricNameError(f"invalid metric name {name!r}")
        return name

    def _claim_kind(self, name: str, kind: str) -> None:
        existing = self._kinds.get(name)
        if existing is not None and existing != kind:
            raise MetricKindError(f"metric {name!r} already registered as {existing}")
        self._kinds[name] = kind

    def counter(self, name: str, n: int | float = 1) -> float:
        self._check_name(name)
        number = _finite_number(n, "counter increment")
        if number < 0:
            raise ValueError(f"counter increment must be >= 0, got {n!r}")
        with self._lock:
            total = self._counters.get(name, 0.0) + number
            if not math.isfinite(total):
                raise ValueError(f"counter total must be finite, got {total!r}")
            self._claim_kind(name, "counter")
            self._counters[name] = total
            return total

    def gauge(self, name: str, value: int | float) -> None:
        self._check_name(name)
        _finite_number(value, "gauge value")
        with self._lock:
            self._claim_kind(name, "gauge")
            self._gauges[name] = value

    def observe_ms(self, name: str, ms: float) -> None:
        self._check_name(name)
        value = _finite_number(ms, "timer observation")
        if value < 0:
            raise ValueError(f"timer observation must be >= 0, got {ms!r}")
        with self._lock:
            stats = self._timers.get(name)
            if stats is None:
                self._claim_kind(name, "timer")
                self._timers[name] = {
                    "count": 1,
                    "sum": value,
                    "min": value,
                    "max": value,
                }
            else:
                new_sum = stats["sum"] + value
                if not math.isfinite(new_sum):
                    raise ValueError(f"timer sum must be finite, got {new_sum!r}")
                stats["count"] += 1
                stats["sum"] = new_sum
                if value < stats["min"]:
                    stats["min"] = value
                if value > stats["max"]:
                    stats["max"] = value

    def timer(self, name: str) -> "TimerHandle":
        self._check_name(name)
        with self._lock:
            self._claim_kind(name, "timer")
        return TimerHandle(self, name)

    def value(self, name: str) -> int | float | dict[str, float] | None:
        self._check_name(name)
        with self._lock:
            if name in self._counters:
                return self._counters[name]
            if name in self._gauges:
                return self._gauges[name]
            stats = self._timers.get(name)
            if stats is not None:
                return _timer_summary(stats)
            return None

    def names(self) -> list[str]:
        with self._lock:
            return sorted(self._kinds)

    def snapshot(self) -> dict[str, Any]:
        with self._lock:
            counters = {key: self._counters[key] for key in sorted(self._counters)}
            gauges = {key: self._gauges[key] for key in sorted(self._gauges)}
            timers = {key: _timer_summary(self._timers[key]) for key in sorted(self._timers)}
        return {
            "schema": SNAPSHOT_SCHEMA,
            "counters": counters,
            "gauges": gauges,
            "timers": timers,
        }

    def reset(self, prefix: str | None = None) -> None:
        if prefix is not None and prefix not in PREFIXES:
            raise ValueError(f"unknown metric prefix {prefix!r}")
        with self._lock:
            known = set(self._kinds) | set(self._counters) | set(self._gauges) | set(self._timers)
            for name in known:
                if prefix is not None and not name.startswith(prefix + "."):
                    continue
                self._kinds.pop(name, None)
                self._counters.pop(name, None)
                self._gauges.pop(name, None)
                self._timers.pop(name, None)


def _timer_summary(stats: dict[str, float]) -> dict[str, float]:
    count = int(stats["count"])
    total = float(stats["sum"])
    return {
        "count": count,
        "sum": total,
        "min": float(stats["min"]),
        "max": float(stats["max"]),
        "avg": (total / count) if count else 0.0,
    }


class TimerHandle:
    def __init__(self, metrics: "Metrics", name: str) -> None:
        self._metrics = metrics
        self._name = name
        self._start: float = 0.0
        self._elapsed_ms: float = 0.0

    def __enter__(self) -> "TimerHandle":
        self._start = time.perf_counter()
        self._elapsed_ms = 0.0
        return self

    def __exit__(self, exc_type, exc, tb) -> bool:
        elapsed = (time.perf_counter() - self._start) * 1000.0
        self._elapsed_ms = max(0.0, elapsed)
        self._metrics.observe_ms(self._name, self._elapsed_ms)
        return False

    @property
    def elapsed_ms(self) -> float:
        return self._elapsed_ms


METRICS: Metrics = Metrics()


def counter(name: str, n: int | float = 1) -> float:
    return METRICS.counter(name, n)


def gauge(name: str, value: int | float) -> None:
    METRICS.gauge(name, value)


def observe_ms(name: str, ms: float) -> None:
    METRICS.observe_ms(name, ms)


def timer(name: str) -> TimerHandle:
    return METRICS.timer(name)


def value(name: str) -> int | float | dict[str, float] | None:
    return METRICS.value(name)


def names() -> list[str]:
    return METRICS.names()


def snapshot() -> dict[str, Any]:
    return METRICS.snapshot()


def reset(prefix: str | None = None) -> None:
    METRICS.reset(prefix)
