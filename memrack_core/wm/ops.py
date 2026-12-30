"""ops.py — agent-neutral working-memory surface (W1 WM).

`WmOps` is the one face a client/adapter drives for a session:

    observe(text|turn) -> recall(query) -> publish(hits) -> snapshot()
    -> advance_turn() -> select(policy) -> reset()

Laws baked in here:
- One instance per session; every entry point takes one lock (thread-safe).
- Nothing here imports LTM, backends, flows or a store: the search callable
  is injected into `RecallEngine` (`search_fn(query) -> list[hits]`).
- Telemetry goes to `memrack_core.kernel.telemetry` under the `wm.*`
  namespace: recall runs/hits/stale, hints, pins (gauge, added, refreshed,
  evicted), selected/evicted tokens, selection runs and hysteresis skips.
  Telemetry failures never abort a WM operation (counters are best-effort).
- `observe` tracks the conversation text: the previous text becomes the
  `last_context` that the next recall query prepends; the active observation
  yields a bounded `Hint`.
- `advance_turn` always decays the pinboard (never skipped) and reports the
  evicted pins/tokens; `publish` seeds fresh hits; `select` runs the
  hysteresis selection and remembers the selected refs for the next round;
  `reset` clears the pinboard, the turn clock, the scope and bumps the recall
  generation (in-flight recalls of the old session become stale).
- `epoch` is the session epoch for late recall results from the global recall
  scheduler: it starts at 0 and bumps ONLY in `bind_scope` and `reset` (the
  session-boundary operations). Ordinary turns, `observe`, `publish`,
  `advance_turn` and `select` never bump it, so results arriving on later
  turns of the same session still publish. Callers pass `ops.epoch` as the
  scheduler's `epoch_expected` and guard their callback with
  `ops.epoch == epoch`.
- `prepare_query(text)` builds the same bounded recall query as the automatic
  recall engine (text + active pins + last context) without running a search;
  the scheduler-driven flow uses it to enqueue the async search.
"""

from __future__ import annotations

import threading
from collections.abc import Iterable, Mapping
from typing import Any, Callable

from memrack_core.kernel import telemetry
from memrack_core.kernel.contracts import Hint, Pin, ScopeKey, SelectionPolicy, SelectionResult
from . import selection
from .pinboard import Pinboard
from .recall import RecallEngine, prepare_query

__all__ = ["WmOps"]

# telemetry names (kernel.telemetry NAME_RE: wm.<segment>...)
M_RECALL_RUNS = "wm.recall.runs"
M_RECALL_HITS = "wm.recall.hits"
M_RECALL_STALE = "wm.recall.stale"
M_HINTS = "wm.hints"
M_PINS = "wm.pins"
M_PINS_ADDED = "wm.pins.added"
M_PINS_REFRESHED = "wm.pins.refreshed"
M_PINS_EVICTED = "wm.pins.evicted"
M_TOKENS_EVICTED = "wm.tokens.evicted"
M_TOKENS_SELECTED = "wm.tokens.selected"
M_SELECTION_RUNS = "wm.selection.runs"
M_HYSTERESIS_SKIPS = "wm.selection.hysteresis_skips"


def _wm_section(config: Any) -> Any:
    if isinstance(config, Mapping):
        nested = config.get("wm")
        return nested if isinstance(nested, Mapping) else config
    if config is None:
        return {}
    return getattr(config, "wm", config)


def _ping(counter: Callable[..., Any], name: str, n: int | float = 1) -> None:
    """Best-effort telemetry: a metric failure must never abort a WM operation."""
    try:
        counter(name, n)
    except Exception:
        pass


class WmOps:
    """Agent-neutral working-memory operations for one session (thread-safe)."""

    def __init__(
        self,
        config: Any = None,
        *,
        scope: ScopeKey | None = None,
        policy: SelectionPolicy | None = None,
        search_fn: Callable[[str], Iterable[Any]] | None = None,
        vec_fn: Callable[[str], Iterable[Any]] | None = None,
    ) -> None:
        if scope is not None and not scope.session:
            raise ValueError(
                "WmOps scope needs an explicit session — no working memory "
                "without an unambiguous session assignment"
            )
        self._lock = threading.RLock()
        self._config = config
        self._pinboard = Pinboard.from_config(config, scope=scope)
        self._recall_engine = RecallEngine(
            self._pinboard, config, search_fn=search_fn, vec_fn=vec_fn
        )
        self._policy = (
            policy if isinstance(policy, SelectionPolicy)
            else SelectionPolicy.from_config(config)
        )
        self._last_text = ""
        self._last_context = ""
        self._last_query = ""
        self._last_hint: Hint | None = None
        self._observed_turn = 0
        self._previous_selected: tuple[str, ...] = ()
        self._epoch = 0
        _ping(telemetry.gauge, M_PINS, self._pinboard.size)

    # ── state accessors ──

    @property
    def pinboard(self) -> Pinboard:
        return self._pinboard

    @property
    def recall_engine(self) -> RecallEngine:
        return self._recall_engine

    @property
    def policy(self) -> SelectionPolicy:
        return self._policy

    @property
    def turn(self) -> int:
        return self._pinboard.turn

    @property
    def generation(self) -> int:
        return self._recall_engine.generation

    @property
    def epoch(self) -> int:
        """Session epoch: 0 at creation, bumped only by `bind_scope`/`reset`."""
        with self._lock:
            return self._epoch

    def prepare_query(self, text: Any = None) -> str:
        """The bounded recall query (text + active pins + last context)."""
        with self._lock:
            raw = self._last_text if text is None else text
            pins = self._pinboard.snapshot()
            context = self._last_context
        return prepare_query(raw or "", pins=pins, last_context=context)

    # ── operations ──

    def observe(self, text: Any = None, turn: int | None = None) -> dict[str, Any]:
        """Record the current observation (text and/or turn); returns the hint."""
        with self._lock:
            hint = self._last_hint
            if text is not None:
                new_text = str(text)
                if new_text.strip():
                    if self._last_text and self._last_text != new_text:
                        self._last_context = self._last_text
                    self._last_text = new_text
                    hint = self._recall_engine.make_hint(new_text, source="observe")
                    self._last_hint = hint
                    _ping(telemetry.counter, M_HINTS)
            if turn is not None:
                self._observed_turn = int(turn)
            return {
                "turn": self._pinboard.turn,
                "observed_turn": self._observed_turn,
                "hint": hint.as_dict() if hint is not None else None,
            }

    def recall(
        self,
        query: Any = None,
        *,
        text: Any = None,
        last_context: Any = None,
        limit: int | None = None,
        search_fn: Callable[[str], Iterable[Any]] | None = None,
    ) -> dict[str, Any]:
        """Run one automatic recall (engine guard + publish + telemetry)."""
        with self._lock:
            if query is not None:
                raw = query
            elif text is not None:
                raw = text
            else:
                raw = self._last_text
            context = self._last_context if last_context is None else last_context
        result = self._recall_engine.recall(
            raw or "", last_context=context, limit=limit, search_fn=search_fn
        )
        with self._lock:
            _ping(telemetry.counter, M_RECALL_RUNS)
            _ping(telemetry.counter, M_HINTS)
            if result.get("stale"):
                _ping(telemetry.counter, M_RECALL_STALE)
            else:
                _ping(telemetry.counter, M_RECALL_HITS, len(result.get("hits") or []))
                self._last_query = str(result.get("query") or "")
                raw_hint = result.get("hint")
                if isinstance(raw_hint, Mapping):
                    self._last_hint = Hint.from_dict(raw_hint)
            _ping(telemetry.gauge, M_PINS, self._pinboard.size)
        return result

    def publish(self, hits: Iterable[Any] | None, query: str = "") -> dict[str, int]:
        """Publish fresh hits onto the pinboard (seed/refresh only)."""
        with self._lock:
            report = self._pinboard.seed(hits, query=query or self._last_query)
            if report["added"]:
                _ping(telemetry.counter, M_PINS_ADDED, report["added"])
            if report["refreshed"]:
                _ping(telemetry.counter, M_PINS_REFRESHED, report["refreshed"])
            _ping(telemetry.gauge, M_PINS, report["size"])
            return report

    def snapshot(self) -> list[Pin]:
        """The current pinboard snapshot (copies, deterministic order)."""
        return self._pinboard.snapshot()

    def select(
        self,
        policy: SelectionPolicy | None = None,
        *,
        previous: Iterable[Any] | None = None,
    ) -> SelectionResult:
        """Run the WM context selection over the current snapshot (+ telemetry)."""
        active_policy = policy if isinstance(policy, SelectionPolicy) else self._policy
        with self._lock:
            prev = self._previous_selected if previous is None else previous
            result = selection.select(self._pinboard.snapshot(), active_policy, previous=prev)
            self._previous_selected = tuple(pin.ref for pin in result.selected)
            _ping(telemetry.counter, M_SELECTION_RUNS)
            _ping(telemetry.counter, M_HYSTERESIS_SKIPS, result.hysteresis_skips)
            _ping(telemetry.gauge, M_TOKENS_SELECTED, result.tokens)
            return result

    def advance_turn(self) -> dict[str, int]:
        """One turn elapsed: decay the pinboard (always) and report evictions."""
        with self._lock:
            evicted_tokens_before = self._pinboard.evicted_tokens
            evicted = self._pinboard.tick_turn()
            delta_tokens = self._pinboard.evicted_tokens - evicted_tokens_before
            if evicted:
                _ping(telemetry.counter, M_PINS_EVICTED, evicted)
            if delta_tokens:
                _ping(telemetry.counter, M_TOKENS_EVICTED, delta_tokens)
            _ping(telemetry.gauge, M_PINS, self._pinboard.size)
            return {
                "turn": self._pinboard.turn,
                "evicted": evicted,
                "evicted_tokens": delta_tokens,
                "size": self._pinboard.size,
            }

    def bind_scope(self, scope: ScopeKey | None) -> int:
        """Bind the session/client scope; a switch clears pins and bumps the generation."""
        with self._lock:
            cleared = self._pinboard.bind_scope(scope)
            self._recall_engine.bump()
            self._epoch += 1  # session boundary: late results of the old scope are stale
            _ping(telemetry.gauge, M_PINS, self._pinboard.size)
            return cleared

    def reset(self) -> dict[str, int]:
        """Session reset: pinboard cleared, turn clock zeroed, generation bumped."""
        with self._lock:
            cleared = self._pinboard.reset()
            generation = self._recall_engine.bump()
            self._epoch += 1  # session boundary: late results of the old session are stale
            self._last_text = ""
            self._last_context = ""
            self._last_query = ""
            self._last_hint = None
            self._observed_turn = 0
            self._previous_selected = ()
            _ping(telemetry.gauge, M_PINS, 0)
            return {"cleared": cleared, "turn": 0, "generation": generation}

    def summary(self, limit: int = 12) -> dict[str, Any]:
        """Status view: pinboard summary plus the last hint/observation slots."""
        with self._lock:
            out = self._pinboard.summary(limit=limit)
            out["observed_turn"] = self._observed_turn
            out["last_query"] = self._last_query
            out["hint"] = self._last_hint.as_dict() if self._last_hint is not None else None
            return out
