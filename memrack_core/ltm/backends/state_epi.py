"""state_epi.py — built-in "state-episodic" backend: READ-ONLY search over Hermes' session history.

The state.db stays canonical and untouched: this backend opens it SQLITE
READ-ONLY (`mode=ro` — no writes, no triggers, no WAL pokes) and exposes the
"episodic" search mode, so past conversations are recallable without copying a
single turn into a memrack store.

Hit = kind "episodic", target `session:<sid>#<msg-id>` — a REFERENCE; the whole
turn lives in state.db and `get()` reads it back from there. Timestamps are
normalized from the epoch float to the house norm (UTC-Z, microseconds).

Capabilities: search + get only. No write/put/ingest/touch. A missing state.db
(or a state.db without `messages_fts`) is an honest environment gap: the
backend initializes, carries NO modes, and reports the gap on its card.
"""

from __future__ import annotations

import re
import sqlite3
import urllib.parse
from datetime import datetime, timezone
from pathlib import Path

from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import default_hermes_home, scope_paths
from ..sdk import MemrackBackend

__all__ = ["StateEpisodicBackend", "export_backend"]

_LOG = get_logger("ltm.state_epi")

_TOKEN_SPLIT_RE = re.compile(r"\W+")
_TARGET_RE = re.compile(r"^session:(.+)#(\d+)$")
_HIT_CONTENT_LIMIT = 320


def _iso_from_epoch(epoch) -> str:
    """state.db stores epoch-float timestamps; normalize to UTC-Z microseconds."""
    try:
        return datetime.fromtimestamp(float(epoch), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return "1970-01-01T00:00:00.000000Z"


def _validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"invalid search limit k {k!r} (expected a positive int)")
    return k


class StateEpisodicBackend(MemrackBackend):
    """Read-only episodic search engine over Hermes' `state.db`."""

    name = "state-episodic"
    best_for = (
        "past session chats and tool results (state.db, READ-ONLY): "
        "who/when/what happened"
    )
    limits = (
        "read-only — no write/heat/ingest; FTS over messages_fts; the state.db "
        "is and stays canonical; no state.db means no episodic mode"
    )
    search_modes = ("episodic",)
    built_in = True

    def __init__(self) -> None:
        super().__init__()
        self._db: sqlite3.Connection | None = None
        self._path: Path | None = None
        self._initialized = False
        # The live environment gap the card builder reads (`cards.py`).
        self._vec_gap = "not initialized"

    # ── lifecycle ──

    def _resolve_path(self, hermes_home, provider_config) -> Path:
        cfg = provider_config if isinstance(provider_config, dict) else {}
        override = cfg.get("state_db") or cfg.get("state_db_path")
        if override:
            return Path(str(override)).expanduser().resolve()
        home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
        return scope_paths(home).state_db

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        path = self._resolve_path(hermes_home, provider_config)
        with self._lock:
            self._close()
            self._path = path
            self._initialized = True
            self._vec_gap = ""
            if not path.is_file():
                self._vec_gap = (
                    f"state.db not present at {path} — no episodic history to search"
                )
                _LOG.info("state-episodic degraded: %s", self._vec_gap)
                return
            quoted = urllib.parse.quote(str(path), safe="/")
            try:
                db = sqlite3.connect(
                    f"file:{quoted}?mode=ro",
                    uri=True,
                    check_same_thread=False,
                    timeout=5.0,
                )
            except sqlite3.Error as exc:
                self._vec_gap = f"state.db read-only attach failed: {exc}"
                _LOG.warning("state-episodic degraded: %s", self._vec_gap)
                return
            try:
                db.execute("SELECT rowid FROM messages_fts LIMIT 1").fetchone()
            except sqlite3.Error as exc:
                db.close()
                self._vec_gap = f"messages_fts missing (older state.db): {exc}"
                _LOG.warning("state-episodic degraded: %s", self._vec_gap)
                return
            self._db = db
            _LOG.info("state-episodic attached (READ-ONLY): %s", path)

    def _close(self) -> None:
        if self._db is not None:
            try:
                self._db.close()
            except sqlite3.Error:
                _LOG.warning("state-episodic connection close failed")
            finally:
                self._db = None

    def shutdown(self) -> None:
        with self._lock:
            self._close()
            if self._initialized:
                self._initialized = False
                self._vec_gap = "state-episodic was shut down — initialize() to re-attach state.db"

    @property
    def db_path(self) -> Path | None:
        return self._path

    @property
    def env_gap(self) -> str:
        return self._vec_gap

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            if not self._initialized:
                raise RuntimeError("state-episodic backend is not initialized")
            raise ValueError(f"state-episodic not available: {self._vec_gap}")
        return self._db

    # ── card ──

    def card_modes(self) -> tuple[str, ...]:
        return ("episodic",) if self._db is not None else ()

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        """Episodic hits: fts5 MATCH over the message content (tokens quoted, OR)."""
        if mode != "episodic":
            raise ValueError(
                f"this engine carries mode {mode!r} not (modes: {list(self.card_modes())})"
            )
        _validate_k(k)
        if not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        if not isinstance(session_id, str):
            raise ValueError(f"invalid session_id {session_id!r} (expected str)")
        tokens = [t for t in _TOKEN_SPLIT_RE.split(query.strip().replace('"', "")) if t]
        if not tokens:
            return []
        with self._lock:
            db = self._connection()
            fragment = " OR ".join(f'"{t}"' for t in tokens)
            sql = (
                "SELECT m.id, m.session_id, m.role, m.timestamp,"
                " snippet(messages_fts, 0, '<mark>', '</mark>', ' … ', 24) AS snip"
                " FROM messages_fts JOIN messages m ON m.id = messages_fts.rowid"
                " WHERE messages_fts MATCH ? AND m.active = 1"
                " ORDER BY bm25(messages_fts) LIMIT ?"
            )
            rows = db.execute(sql, (fragment, k)).fetchall()
        hits: list[dict] = []
        for i, (msg_id, sid, role, ts, snip) in enumerate(rows, 1):
            hits.append(
                {
                    "backend": self.name,
                    "kind": "episodic",
                    "id": msg_id,
                    "rank": i,
                    "content": f"{role}: {snip}"[:_HIT_CONTENT_LIMIT],
                    "target": f"session:{sid}#{msg_id}",
                    "ts": _iso_from_epoch(ts),
                    "snippet": snip,
                }
            )
        return hits

    # ── get ──

    def get(self, target) -> dict | None:
        """Whole turn for `session:<sid>#<msg-id>`; None when not (or no longer) present."""
        if not isinstance(target, str) or not target:
            return None
        match = _TARGET_RE.match(target)
        if match is None:
            return None
        session_id, raw_id = match.group(1), match.group(2)
        if not session_id:
            return None
        try:
            msg_id = int(raw_id)
        except ValueError:
            return None
        with self._lock:
            db = self._connection()
            row = db.execute(
                "SELECT id, session_id, role, content, timestamp, active"
                " FROM messages WHERE id=? AND session_id=?",
                (msg_id, session_id),
            ).fetchone()
        if row is None:
            return None
        msg_id, sid, role, content, ts, active = row
        return {
            "target": f"session:{sid}#{msg_id}",
            "kind": "episodic",
            "content": content if isinstance(content, str) else "",
            "rev": None,
            "ts": _iso_from_epoch(ts),
            "meta": {
                "session_id": sid,
                "message_id": msg_id,
                "role": role,
                "active": bool(active),
            },
        }

    # ── provider hooks (writeless readback) ──

    def on_turn(self, user, assistant, *, session_id=""):
        return None

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        return None

    def on_session_end(self, messages, *, session_id=""):
        return None

    def prefetch(self, query, *, session_id=""):
        return ""

    def system_prompt_block(self):
        return ""


def export_backend() -> StateEpisodicBackend:
    return StateEpisodicBackend()
