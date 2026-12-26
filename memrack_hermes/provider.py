"""Memory-provider bridge: the working-memory loop over memrack_core.

Three channels fill one pinboard per session:

* **user hashtags** — ``on_turn_start`` runs the reactive recall on the message;
* **assistant text** — ``sync_turn`` parses the ``RECALL: #a #b`` line into the
  hint store;
* **assistant tool** — the ``memrack_recall_terms`` tool writes a hint directly
  (it wins over a text hint of the same turn).

``queue_prefetch`` runs the tiered recall for the stored hint (the fast modes
in the prototype — the slow vec tier needs a rack that carries vec);
``prefetch`` selects the stable block from the pinboard. Recall never warms
heat: the core search binding keeps ``touch=False``.
"""

from __future__ import annotations

import threading
from dataclasses import dataclass
from typing import Any

from hermes_sdk.memory import RecallStatus
from hermes_sdk.providers import MemoryProvider

from ._core import (
    HINT_INSTRUCTION,
    Pinboard,
    Selector,
    automatic_recall,
    hint_from_turn,
    ltm_search_binding,
    reactive_recall,
)
from .rack import SERVICE
from .wm import HINTS, scope_key


@dataclass
class _SessionState:
    scope: Any
    pinboard: Pinboard
    selector: Selector


class MemrackProvider(MemoryProvider):
    """The Hermes memory-manager slot for memrack.

    One pinboard, selector and hint slot per session; the recall paths never
    raise into the turn — a failure lands in ``last_outcome`` instead.
    """

    name = "memrack-dev"
    provider_label = "memrack"

    def __init__(self) -> None:
        self._lock = threading.RLock()
        self._sessions: dict[str, _SessionState] = {}
        self._session_id = ""
        self._hermes_home: Any = None
        self._platform = ""
        self._agent_context = "primary"
        self._last_status: RecallStatus | None = None
        self.last_outcome: dict[str, Any] = {}

    # -- lifecycle -----------------------------------------------------------

    def is_available(self) -> bool:
        return True

    def initialize(self, session_id: str, **kwargs) -> None:
        self._session_id = session_id or ""
        self._hermes_home = kwargs.get("hermes_home")
        self._platform = str(kwargs.get("platform") or "")
        self._agent_context = str(kwargs.get("agent_context") or "primary")
        if self._hermes_home is not None:
            # the provider's own profile home decides the rack (the plugin setup
            # binds the same home for tool calls in the same process)
            SERVICE.bind(self._hermes_home)

    def shutdown(self) -> None:
        try:
            for backend in SERVICE.rack().backends.values():
                close = getattr(backend, "shutdown", None)
                if callable(close):
                    close()
        except Exception:  # a teardown never blocks the process exit
            pass

    # -- shared helpers ------------------------------------------------------

    def _session(self, session_id: str = "") -> _SessionState:
        sid = session_id or self._session_id
        with self._lock:
            state = self._sessions.get(sid)
            if state is None:
                scope = scope_key(self._hermes_home, sid)
                state = _SessionState(scope=scope, pinboard=Pinboard(scope),
                                      selector=Selector())
                self._sessions[sid] = state
            return state

    def _search(self):
        rack = SERVICE.rack()
        return ltm_search_binding(rack.backends, rack.cards, touch=False)

    # -- context in ----------------------------------------------------------

    def system_prompt_block(self) -> str:
        """Static hint instruction (stable text — safe for the prompt cache)."""
        return HINT_INSTRUCTION

    def on_turn_start(self, turn_number: int, message: str, **kwargs: Any) -> None:
        """Advance the board and run the reactive channel for user hashtags."""
        session_id = str(kwargs.get("session_id") or "")
        state = self._session(session_id)
        state.pinboard.advance_turn()
        if self._agent_context not in ("", "primary"):
            return
        try:
            outcome = reactive_recall(message, state.pinboard, search=self._search(),
                                      limit=5, tier="fast", turn=turn_number,
                                      session=state.scope.session)
            self.last_outcome = outcome.as_dict()
        except Exception as exc:  # one recall never breaks the turn
            self.last_outcome = {"skipped": "error", "errors": [str(exc)]}

    def sync_turn(self, user_content: str, assistant_content: str, *,
                  session_id: str = "", messages: Any = None,
                  turn_author: Any = None) -> None:
        """Read the assistant text hint for the next turn (a tool hint wins)."""
        state = self._session(session_id)
        pending = HINTS.peek(state.scope)
        if pending is not None and pending.source == "tool":
            return
        hint = hint_from_turn("text", assistant_text=assistant_content,
                              turn=state.pinboard.turn, session=state.scope.session)
        if hint is not None:
            HINTS.put(state.scope, hint)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        """Run the tiered recall for the stored hint and seed the pinboard."""
        state = self._session(session_id)
        hint = HINTS.consume(state.scope)
        if hint is None:
            self.last_outcome = {"skipped": "no hint"}
            return
        try:
            outcome = automatic_recall(hint, state.pinboard, search=self._search(),
                                       limit=5, tier="fast")
            self.last_outcome = outcome.as_dict()
        except Exception as exc:  # one recall never breaks the turn
            self.last_outcome = {"skipped": "error", "errors": [str(exc)]}

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        """Select the stable context block from the session pinboard."""
        state = self._session(session_id)
        selection = state.selector.select(state.pinboard.snapshot())
        self._last_status = (
            RecallStatus(provider_label=self.provider_label, count=len(selection.chosen))
            if selection.chosen else None
        )
        return selection.block

    def recall_status(self) -> RecallStatus | None:
        """What the last ``prefetch`` injected; never a stale prior count."""
        return self._last_status

    def get_tool_schemas(self) -> list[dict]:
        return []
