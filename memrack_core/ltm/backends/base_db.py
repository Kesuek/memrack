"""base_db.py — built-in "base-db" backend, the stdlib floor of the rack.

SQLite-only store (facts + pointers + FTS5), zero external dependencies:
no vector engine, no network, no wiki requirement. Works solo — one backend
is the whole rack (the degradation law). The schema is intentional as-is;
see docs/schema-base-db.md.
"""

from __future__ import annotations

import hashlib
import json
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from memrack_core.kernel.contracts import WRITE_KINDS, utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import (
    assert_scope_contained,
    default_hermes_home,
    enforce_mode,
    scope_paths,
)
from ..sdk import MemrackBackend

__all__ = ["BaseDbBackend"]

_LOG = get_logger("ltm.base_db")
_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")
_FACT_ID_TARGET_RE = re.compile(r"^base-db:(\d+)$")

_SCHEMA = """
CREATE TABLE IF NOT EXISTS facts (
  id      INTEGER PRIMARY KEY AUTOINCREMENT,
  ts      TEXT NOT NULL,
  kind    TEXT NOT NULL,
  content TEXT NOT NULL,
  target  TEXT,
  source  TEXT NOT NULL,
  session_id TEXT,
  hash    TEXT NOT NULL,
  hits    INTEGER NOT NULL DEFAULT 0,
  meta    TEXT
);
CREATE UNIQUE INDEX IF NOT EXISTS fa_hash ON facts(hash);
CREATE TABLE IF NOT EXISTS pointers (
  id       INTEGER PRIMARY KEY,
  subject  TEXT NOT NULL,
  location TEXT NOT NULL,
  kind     TEXT,
  ts       TEXT NOT NULL,
  checked  TEXT
);
CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
    content, content='facts', content_rowid='id');
CREATE VIRTUAL TABLE IF NOT EXISTS pointers_fts USING fts5(
    subject, location, content='pointers', content_rowid='id');
"""

_POINTER_PREFIX = "pointer:"
_FACT_PREFIX = "base-db:"


def _safe_match(query, columns) -> str:
    """Build a safe fts5 MATCH fragment for `columns`.

    Tokens are quoted individually (hyphens and colons are fts5 syntax:
    'Hit-me' reads as column 'me', '10:30' as column '10'). Passthrough
    only for a real leading `word:` naming one of `columns`; stray colons
    (times, URLs) are tokenized and quoted. A single column links tokens
    with OR (bm25 keeps precision); multiple columns link tokens with AND
    inside a column and OR across columns.
    """
    text = (query or "").strip().replace('"', "")
    if not text:
        return ""
    prefix = _COLUMN_PREFIX_RE.match(text)
    if prefix and prefix.group(1) in columns:
        return text
    tokens = [t for t in _TOKEN_SPLIT_RE.split(text) if t]
    if not tokens:
        return ""
    quoted = [f'"{t}"' for t in tokens]
    if len(columns) > 1:
        return " OR ".join(f"{c}:({' '.join(quoted)})" for c in columns)
    return " OR ".join(quoted)


@contextmanager
def _transaction(db):
    """Explicit write transaction: commit on normal exit, rollback on any error."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield db
    except BaseException:
        if db.in_transaction:
            db.execute("ROLLBACK")
        raise
    else:
        if db.in_transaction:
            db.execute("COMMIT")


def _validate_write(kind, content):
    if kind == "curation":  # legacy vocabulary — normalize, never store it
        kind = "curated"
    if kind not in WRITE_KINDS:
        raise ValueError(
            f"invalid write kind {kind!r} (expected one of {list(WRITE_KINDS)})"
        )
    text = content.strip() if isinstance(content, str) else ""
    if not text:
        raise ValueError("empty content")
    return kind, text


def _validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"invalid search limit k {k!r} (expected a positive int)")
    return k


def _owned_by_source(row_target, row_source, base_target) -> bool:
    if isinstance(row_source, str) and row_source == base_target:
        return True
    if isinstance(row_target, str) and (
        row_target == base_target or row_target.startswith(base_target + "#")
    ):
        return True
    return False


class BaseDbBackend(MemrackBackend):
    """Built-in atomic-fact store: facts + pointers + FTS5, stdlib only."""

    name = "base-db"
    best_for = "atomic facts + mirror of memory-writes; exact recall in milliseconds"
    limits = "ONE sentence per row on write; no prose recall, no vectors, no page writes"
    search_modes = ("fts", "pointers")
    built_in = True

    def __init__(self) -> None:
        super().__init__()
        self._db: sqlite3.Connection | None = None
        self._path: Path | None = None

    # ── lifecycle ──

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        home = Path(hermes_home) if hermes_home else default_hermes_home()
        paths = scope_paths(home)
        with self._lock:
            assert_scope_contained(paths)
            paths.ensure()
            db_path = paths.memrack_db
            conn = sqlite3.connect(
                str(db_path),
                check_same_thread=False,
                timeout=5.0,
                isolation_level=None,
            )
            try:
                conn.executescript(_SCHEMA)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA busy_timeout=3000")
            except BaseException:
                conn.close()
                raise
            enforce_mode(db_path, 0o600)
            old = self._db
            self._db = conn
            self._path = db_path
            if old is not None:
                try:
                    old.close()
                except sqlite3.Error:
                    _LOG.warning("base-db old connection close failed")

    def shutdown(self) -> None:
        with self._lock:
            if self._db is not None:
                try:
                    self._db.close()
                finally:
                    self._db = None

    @property
    def db_path(self) -> Path | None:
        return self._path

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            raise RuntimeError("base-db backend is not initialized")
        return self._db

    def _fts_rebuild(self, db: sqlite3.Connection) -> None:
        """Index refresh in a pass after a write batch (cold paths only)."""
        db.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')")
        db.execute("INSERT INTO pointers_fts(pointers_fts) VALUES('rebuild')")

    # ── targets ──

    def _fact_target(self, db: sqlite3.Connection, row_id: int, stored_target) -> str:
        """Every delivered fact target resolves to exactly this row."""
        if (
            isinstance(stored_target, str)
            and stored_target
            and not stored_target.startswith(_POINTER_PREFIX)
        ):
            match = _FACT_ID_TARGET_RE.match(stored_target)
            if match is None or int(match.group(1)) == row_id:
                count = db.execute(
                    "SELECT COUNT(*) FROM facts WHERE target=?", (stored_target,)
                ).fetchone()[0]
                if count == 1:
                    return stored_target
        return f"{_FACT_PREFIX}{row_id}"

    def _choose_fact_target(
        self, db: sqlite3.Connection, row_id: int, target_hint
    ) -> str:
        hint = target_hint.strip() if isinstance(target_hint, str) else ""
        if (
            hint
            and not hint.startswith(_POINTER_PREFIX)
            and _FACT_ID_TARGET_RE.match(hint) is None
        ):
            taken = db.execute(
                "SELECT 1 FROM facts WHERE target=? AND id<>? LIMIT 1", (hint, row_id)
            ).fetchone()
            if taken is None:
                return hint
        return f"{_FACT_PREFIX}{row_id}"

    def _pointer_target(
        self, db: sqlite3.Connection, pointer_id: int, location: str
    ) -> str:
        count = db.execute(
            "SELECT COUNT(*) FROM pointers WHERE location=?", (location,)
        ).fetchone()[0]
        if count <= 1:
            return f"{_POINTER_PREFIX}{location}"
        candidate = f"{_POINTER_PREFIX}{location}#{pointer_id}"
        while (
            db.execute(
                "SELECT 1 FROM pointers WHERE location=? LIMIT 1",
                (candidate[len(_POINTER_PREFIX):],),
            ).fetchone()
            is not None
        ):
            candidate = f"{candidate}#{pointer_id}"
        return candidate

    # ── write ──

    def write(self, kind, content, *, tags=None, target_hint=None, session_id="") -> dict:
        _validate_write(kind, content)
        with self._lock:
            db = self._connection()
            with _transaction(db):
                return self._write_fact_db(
                    db,
                    kind,
                    content,
                    tags=tags,
                    target_hint=target_hint,
                    session_id=session_id,
                    source="write",
                )

    def _write_fact_db(
        self,
        db: sqlite3.Connection,
        kind,
        content,
        *,
        tags=None,
        target_hint=None,
        session_id="",
        source="write",
    ) -> dict:
        kind, text = _validate_write(kind, content)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = json.dumps(
            {"tags": list(tags) if tags else []}, ensure_ascii=False
        )
        now = utc_now_iso()
        cur = db.execute(
            "INSERT OR IGNORE INTO facts(ts, kind, content, target, source,"
            " session_id, hash, hits, meta) VALUES(?,?,?,NULL,?,?,?,0,?)",
            (now, kind, text, source, session_id, digest, meta),
        )
        if cur.rowcount == 0:  # dedupe hit — existing row wins
            row = db.execute(
                "SELECT id, target, ts FROM facts WHERE hash=?", (digest,)
            ).fetchone()
            return {
                "status": "duplicate",
                "id": row[0],
                "target": self._fact_target(db, row[0], row[1]),
                "ts": row[2],
            }
        rowid = cur.lastrowid
        target = self._choose_fact_target(db, rowid, target_hint)
        db.execute("UPDATE facts SET target=? WHERE id=?", (target, rowid))
        # hot path: incrementally index the ONE new row (external-content FTS5);
        # 'rebuild' stays on cold paths (remove / pointer)
        db.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (rowid, text)
        )
        return {"status": "stored", "id": rowid, "target": target, "ts": now}

    def write_pointer(self, subject, location, kind=None) -> None:
        subject = subject.strip() if isinstance(subject, str) else ""
        location = location.strip() if isinstance(location, str) else ""
        if not (subject and location):
            raise ValueError("pointer needs subject AND location")
        now = utc_now_iso()
        with self._lock:
            db = self._connection()
            with _transaction(db):
                db.execute(
                    "INSERT INTO pointers(subject, location, kind, ts, checked)"
                    " VALUES(?,?,?,?,'')",
                    (subject, location, kind, now),
                )
                self._fts_rebuild(db)

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        if mode not in ("fts", "pointers"):
            raise ValueError(
                f"this engine carries mode {mode!r} not (modes: {list(self.card_modes())})"
            )
        _validate_k(k)
        if query is not None and not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        text = (query or "").strip()
        with self._lock:
            db = self._connection()
            if not text:
                return []
            if mode == "fts":
                return self._search_facts(db, text, k)
            return self._search_pointers(db, text, k)

    def _match_rows(self, db, table, sql, fragment, text, k):
        order = f" ORDER BY {table}.rank LIMIT ?"
        try:
            return db.execute(sql + order, (fragment, k)).fetchall()
        except sqlite3.OperationalError as exc:
            _LOG.warning(
                "base-db fts failed on %r: %s — trying quoted phrase", text, exc
            )
        # The fallback fragment is built directly: routing it through _safe_match
        # again would strip its quotes and hand the raw query right back.
        phrase = '"%s"' % text.replace('"', "")
        try:
            return db.execute(sql + order, (phrase, k)).fetchall()
        except sqlite3.OperationalError as exc:
            _LOG.error("base-db fts unusable: %s", exc)
            return None

    def _search_facts(self, db, text, k) -> list[dict]:
        sql = (
            "SELECT facts.id, facts.content AS content, facts.target AS target,"
            " facts.ts AS ts, facts.hits AS hits FROM facts_fts"
            " JOIN facts ON facts.id = facts_fts.rowid"
            " WHERE facts_fts MATCH ?"
        )
        fragment = _safe_match(text, ("content",))
        if fragment:
            rows = self._match_rows(db, "facts_fts", sql, fragment, text, k)
            if rows is None:
                return []
            if rows:
                return self._format_fact_rows(db, rows)
        rows = db.execute(
            "SELECT id, content, target, ts, hits FROM facts"
            " WHERE instr(content, ?) > 0 ORDER BY id LIMIT ?",
            (text, k),
        ).fetchall()
        return self._format_fact_rows(db, rows)

    def _format_fact_rows(self, db, rows) -> list[dict]:
        return [
            {
                "backend": self.name,
                "kind": "fact",
                "id": r[0],
                "rank": i + 1,
                "content": r[1],
                "target": self._fact_target(db, r[0], r[2]),
                "ts": r[3],
                "hits": r[4],
            }
            for i, r in enumerate(rows)
        ]

    def _search_pointers(self, db, text, k) -> list[dict]:
        sql = (
            "SELECT pointers.id AS pid, pointers_fts.subject AS subject,"
            " pointers_fts.location AS location, pointers.kind AS kind,"
            " pointers.ts AS ts FROM pointers_fts"
            " JOIN pointers ON pointers.id = pointers_fts.rowid"
            " WHERE pointers_fts MATCH ?"
        )
        fragment = _safe_match(text, ("subject", "location"))
        if fragment:
            rows = self._match_rows(db, "pointers_fts", sql, fragment, text, k)
            if rows is None:
                return []
            if rows:
                return self._format_pointer_rows(db, rows)
        rows = db.execute(
            "SELECT id, subject, location, kind, ts FROM pointers"
            " WHERE instr(subject, ?) > 0 OR instr(location, ?) > 0"
            " ORDER BY id LIMIT ?",
            (text, text, k),
        ).fetchall()
        return self._format_pointer_rows(db, rows)

    def _format_pointer_rows(self, db, rows) -> list[dict]:
        hits = []
        for i, r in enumerate(rows):
            pid, subject, location, _kind, ts = r
            hits.append(
                {
                    "backend": self.name,
                    "kind": "pointer",
                    "rank": i + 1,
                    "content": f"{subject} -> {location}",
                    "target": self._pointer_target(db, pid, location),
                    "ts": ts,
                }
            )
        return hits

    # ── get ──

    def get(self, target) -> dict | None:
        if not isinstance(target, str) or not target:
            return None
        with self._lock:
            db = self._connection()
            if target.startswith(_POINTER_PREFIX):
                return self._get_pointer(db, target)
            return self._get_fact(db, target)

    def _get_fact(self, db: sqlite3.Connection, target: str) -> dict | None:
        match = _FACT_ID_TARGET_RE.match(target)
        if match:
            row = db.execute(
                "SELECT id, kind, content, target, ts, hits FROM facts WHERE id=?",
                (int(match.group(1)),),
            ).fetchone()
        else:
            row = db.execute(
                "SELECT id, kind, content, target, ts, hits FROM facts"
                " WHERE target=? ORDER BY id LIMIT 1",
                (target,),
            ).fetchone()
        if row is None:
            return None
        fact_id, _kind, content, row_target, ts, hits = row
        return {
            "target": self._fact_target(db, fact_id, row_target),
            "kind": "fact",
            "content": content,
            "rev": None,
            "ts": ts,
            "hits": hits,
        }

    def _get_pointer(self, db: sqlite3.Connection, target: str) -> dict | None:
        rest = target[len(_POINTER_PREFIX):]
        if not rest:
            return None
        row = db.execute(
            "SELECT id, subject, location, ts FROM pointers"
            " WHERE location=? ORDER BY id LIMIT 1",
            (rest,),
        ).fetchone()
        if row is None:
            for candidate in db.execute(
                "SELECT id, subject, location, ts FROM pointers ORDER BY id"
            ).fetchall():
                if self._pointer_target(db, candidate[0], candidate[2]) == target:
                    row = candidate
                    break
        if row is None:
            return None
        _pid, subject, location, ts = row
        return {
            "target": target,
            "kind": "pointer",
            "content": f"{subject} -> {location}",
            "rev": None,
            "ts": ts,
            "hits": 0,
        }

    # ── heat ──

    def touch(self, ids) -> int:
        int_ids = [
            i for i in ids if isinstance(i, int) and not isinstance(i, bool)
        ]
        touched = 0
        with self._lock:
            db = self._connection()
            if not int_ids:
                return 0
            with _transaction(db):
                for i in int_ids:
                    cur = db.execute("UPDATE facts SET hits=hits+1 WHERE id=?", (i,))
                    if cur.rowcount > 0:
                        touched += cur.rowcount
        return touched

    # ── provider hooks ──

    def on_turn(self, user, assistant, *, session_id=""):
        """Turns are not copied into facts (episodic data stays in Hermes' state.db)."""
        return None

    def on_session_end(self, messages, *, session_id=""):
        """No automated consolidation here."""
        return None

    def prefetch(self, query, *, session_id=""):
        """No search noise in prefetch — the card arrives at the provider."""
        return ""

    def system_prompt_block(self):
        return ""

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        # The target identifies THE ENTRY, not the file: every mirrored write
        # gets a per-entry target (hash8 suffix). A shared target would let the
        # RRF merge collapse N entries into one and a remove sweep siblings away.
        base_target = f"builtin:{target or 'memory'}"
        previous = str((metadata or {}).get("previous_content") or "").strip()
        if action in ("add", "patch", "replace"):
            _validate_write("explicit", content)
            raw_content = content if isinstance(content, str) else ""
            entry_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:8]
            with self._lock:
                db = self._connection()
                with _transaction(db):
                    if previous and action in ("patch", "replace"):
                        # patch/replace respect previous_content: the old entry
                        # leaves and the edited entry arrives in ONE transaction
                        removal = self._remove_facts_db(db, previous, base_target)
                        if removal["status"] == "ambiguous":
                            return removal
                    return self._write_fact_db(
                        db,
                        "explicit",
                        content,
                        tags=[action] if action not in ("add",) else None,
                        target_hint=f"{base_target}#{entry_hash}",
                        session_id=session_id,
                        source=base_target,
                    )
        if action == "remove":
            return self._remove_facts(previous or (content or "").strip(), base_target)
        return {"status": "ignored", "reason": "unknown action %r" % action}

    def _remove_facts(self, needle, base_target) -> dict:
        with self._lock:
            db = self._connection()
            with _transaction(db):
                return self._remove_facts_db(db, needle, base_target)

    def _remove_facts_db(self, db, needle, base_target) -> dict:
        """Remove by EXACT source-scoped identity first, else contained substring.

        Only rows owned by `base_target` are candidates. A needle that matches
        nothing falls back to a contained substring search scoped to the same
        source: ONE hit removes and reports what went; MULTIPLE hits remove
        NOTHING and return status ambiguous with the candidates (id/target/
        snippet) for a targeted choice.
        """
        needle = (needle or "").strip()
        if not needle:
            return {
                "status": "not_found",
                "needle": needle,
                "match": "none",
                "removed": 0,
                "rows": [],
            }
        needle_hash = hashlib.sha256(needle.encode("utf-8")).hexdigest()
        precise_target = f"{base_target}#{needle_hash[:8]}"
        rows = db.execute(
            "SELECT id, target, content, source FROM facts WHERE hash=? OR target=?",
            (needle_hash, precise_target),
        ).fetchall()
        match = "exact"
        owned = [
            r
            for r in rows
            if r[1] == precise_target
            or _owned_by_source(r[1], r[3], base_target)
        ]
        if not owned:
            match = "substring"
            rows = db.execute(
                "SELECT id, target, content, source FROM facts"
                " WHERE instr(content, ?) > 0 ORDER BY id",
                (needle,),
            ).fetchall()
            owned = [
                r for r in rows if _owned_by_source(r[1], r[3], base_target)
            ]
        if len(owned) > 1:
            candidates = [
                {
                    "id": i,
                    "target": self._fact_target(db, i, t),
                    "snippet": c[:80],
                }
                for i, t, c, _s in owned
            ]
            return {
                "status": "ambiguous",
                "needle": needle,
                "match": match,
                "removed": 0,
                "rows": [],
                "candidates": candidates,
            }
        if not owned:
            return {
                "status": "not_found",
                "needle": needle,
                "match": match,
                "removed": 0,
                "rows": [],
            }
        i, t, c, _s = owned[0]
        report_rows = [
            {"target": self._fact_target(db, i, t), "content": c[:80]}
        ]
        db.execute("DELETE FROM facts WHERE id=?", (i,))
        self._fts_rebuild(db)  # cold path: rebuild after a batch delete
        return {
            "status": "removed",
            "needle": needle,
            "match": match,
            "removed": 1,
            "rows": report_rows,
        }

    # ── card ──

    def card_modes(self) -> tuple[str, ...]:
        return ("fts", "pointers")
