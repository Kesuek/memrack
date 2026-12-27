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
from pathlib import Path

from memrack_core.kernel.contracts import WRITE_KINDS, utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import default_hermes_home, enforce_mode, scope_paths
from ..sdk import MemrackBackend

__all__ = ["BaseDbBackend"]

_LOG = get_logger("ltm.base_db")
_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")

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
        paths.ensure()
        self._path = paths.memrack_db
        with self._lock:
            if self._db is not None:
                self._db.close()
                self._db = None
            self._db = sqlite3.connect(
                str(self._path), check_same_thread=False, timeout=5.0
            )
            self._db.executescript(_SCHEMA)
            self._db.execute("PRAGMA journal_mode=WAL")
            self._db.execute("PRAGMA busy_timeout=3000")
            self._db.commit()
        enforce_mode(self._path, 0o600)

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

    def _fts_rebuild(self) -> None:
        """Index refresh in a pass after a write batch (cold paths only)."""
        db = self._connection()
        db.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')")
        db.execute("INSERT INTO pointers_fts(pointers_fts) VALUES('rebuild')")

    # ── write ──

    def write(self, kind, content, *, tags=None, target_hint=None, session_id="") -> dict:
        db = self._connection()
        if kind == "curation":  # legacy vocabulary — normalize, never store it
            kind = "curated"
        if kind not in WRITE_KINDS:
            raise ValueError(
                f"invalid write kind {kind!r} (expected one of {list(WRITE_KINDS)})"
            )
        text = content.strip() if isinstance(content, str) else ""
        if not text:
            raise ValueError("empty content")
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = json.dumps(
            {"tags": list(tags) if tags else []}, ensure_ascii=False
        )
        now = utc_now_iso()
        with self._lock:
            cur = db.execute(
                "INSERT OR IGNORE INTO facts(ts, kind, content, target, source,"
                " session_id, hash, hits, meta) VALUES(?,?,?,?,?,?,?,0,?)",
                (now, kind, text, target_hint, "write", session_id, digest, meta),
            )
            if cur.rowcount == 0:  # dedupe hit — existing row wins
                row = db.execute(
                    "SELECT id, target, ts FROM facts WHERE hash=?", (digest,)
                ).fetchone()
                return {
                    "status": "duplicate",
                    "id": row[0],
                    "target": row[1] or f"{_FACT_PREFIX}{row[0]}",
                    "ts": row[2],
                }
            rowid = cur.lastrowid
            target = target_hint or f"{_FACT_PREFIX}{rowid}"
            db.execute("UPDATE facts SET target=? WHERE id=?", (target, rowid))
            # hot path: incrementally index the ONE new row (external-content FTS5);
            # 'rebuild' stays on cold paths (remove / pointer)
            db.execute(
                "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (rowid, text)
            )
            db.commit()
        return {"status": "stored", "id": rowid, "target": target, "ts": now}

    def write_pointer(self, subject, location, kind=None) -> None:
        db = self._connection()
        subject = subject.strip() if isinstance(subject, str) else ""
        location = location.strip() if isinstance(location, str) else ""
        if not (subject and location):
            raise ValueError("pointer needs subject AND location")
        now = utc_now_iso()
        with self._lock:
            db.execute(
                "INSERT INTO pointers(subject, location, kind, ts, checked)"
                " VALUES(?,?,?,?,'')",
                (subject, location, kind, now),
            )
            self._fts_rebuild()
            db.commit()

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        self._connection()
        if mode == "fts":
            rows = self._fts_query(
                query, k, "facts_fts",
                "SELECT facts.id, facts.content AS content, facts.target AS target,"
                " facts.ts AS ts, facts.hits AS hits FROM facts_fts"
                " JOIN facts ON facts.id = facts_fts.rowid"
                " WHERE facts_fts MATCH ?",
                ("content",),
            )
            return [
                {
                    "backend": self.name,
                    "kind": "fact",
                    "id": r[0],
                    "rank": i + 1,
                    "content": r[1],
                    "target": r[2] or f"{_FACT_PREFIX}{r[0]}",
                    "ts": r[3],
                    "hits": r[4],
                }
                for i, r in enumerate(rows)
            ]
        if mode == "pointers":
            rows = self._fts_query(
                query, k, "pointers_fts",
                "SELECT pointers_fts.subject AS subject,"
                " pointers_fts.location AS location,"
                " pointers.kind AS kind, pointers.ts AS ts FROM pointers_fts"
                " JOIN pointers ON pointers.id = pointers_fts.rowid"
                " WHERE pointers_fts MATCH ?",
                ("subject", "location"),
            )
            return [
                {
                    "backend": self.name,
                    "kind": "pointer",
                    "rank": i + 1,
                    "content": f"{r[0]} -> {r[1]}",
                    "target": f"{_POINTER_PREFIX}{r[1]}",
                    "ts": r[3],
                }
                for i, r in enumerate(rows)
            ]
        raise ValueError(
            f"this engine carries mode {mode!r} not (modes: {list(self.card_modes())})"
        )

    def _fts_query(self, query, k, table, sql, columns) -> list[tuple]:
        db = self._connection()
        text = (query or "").strip()
        if not text:
            return []
        fragment = _safe_match(text, columns)
        if not fragment:
            return []
        order = f" ORDER BY {table}.rank LIMIT ?"
        with self._lock:
            try:
                return db.execute(sql + order, (fragment, k)).fetchall()
            except sqlite3.OperationalError as exc:
                _LOG.warning(
                    "base-db fts failed on %r: %s — trying quoted phrase", text, exc
                )
        # The fallback fragment is built directly: routing it through _safe_match
        # again would strip its quotes and hand the raw query right back.
        phrase = '"%s"' % text.replace('"', "")
        with self._lock:
            try:
                return db.execute(sql + order, (phrase, k)).fetchall()
            except sqlite3.OperationalError as exc:
                _LOG.error("base-db fts unusable: %s", exc)
                return []

    # ── get ──

    def get(self, target) -> dict | None:
        db = self._connection()
        if not isinstance(target, str) or not target:
            return None
        with self._lock:
            if target.startswith(_POINTER_PREFIX):
                return self._get_pointer(db, target)
            return self._get_fact(db, target)

    def _get_fact(self, db: sqlite3.Connection, target: str) -> dict | None:
        row = db.execute(
            "SELECT id, kind, content, target, ts, hits FROM facts WHERE target=?",
            (target,),
        ).fetchone()
        if row is None and target.startswith(_FACT_PREFIX):
            raw_id = target[len(_FACT_PREFIX):]
            if raw_id.isdigit():
                row = db.execute(
                    "SELECT id, kind, content, target, ts, hits FROM facts WHERE id=?",
                    (int(raw_id),),
                ).fetchone()
        if row is None:
            return None
        fact_id, _kind, content, row_target, ts, hits = row
        return {
            "target": row_target or f"{_FACT_PREFIX}{fact_id}",
            "kind": "fact",
            "content": content,
            "rev": None,
            "ts": ts,
            "hits": hits,
        }

    def _get_pointer(self, db: sqlite3.Connection, target: str) -> dict | None:
        location = target[len(_POINTER_PREFIX):]
        if not location:
            return None
        row = db.execute(
            "SELECT subject, location, ts FROM pointers WHERE location=?",
            (location,),
        ).fetchone()
        if row is None:
            return None
        subject, row_location, ts = row
        return {
            "target": f"{_POINTER_PREFIX}{row_location}",
            "kind": "pointer",
            "content": f"{subject} -> {row_location}",
            "rev": None,
            "ts": ts,
            "hits": 0,
        }

    # ── heat ──

    def touch(self, ids) -> int:
        db = self._connection()
        int_ids = [
            i for i in ids if isinstance(i, int) and not isinstance(i, bool)
        ]
        if not int_ids:
            return 0
        touched = 0
        with self._lock:
            for i in int_ids:
                cur = db.execute("UPDATE facts SET hits=hits+1 WHERE id=?", (i,))
                touched += cur.rowcount if cur.rowcount > 0 else 0
            db.commit()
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
            if previous and action in ("patch", "replace"):
                # patch/replace respect previous_content: the old entry goes
                # out first, the edited entry arrives as the fresh row
                self._remove_facts(previous, base_target)
            raw_content = content if isinstance(content, str) else ""
            entry_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:8]
            return self.write(
                "explicit",
                content,
                tags=[action] if action not in ("add",) else None,
                target_hint=f"{base_target}#{entry_hash}",
                session_id=session_id,
            )
        if action == "remove":
            return self._remove_facts(previous or (content or "").strip(), base_target)
        return {"status": "ignored", "reason": "unknown action %r" % action}

    def _remove_facts(self, needle, base_target) -> dict:
        """Remove by EXACT identity first (dedupe hash OR per-entry target).

        A needle that matches nothing falls back to a contained substring
        search: ONE hit removes and reports what went; MULTIPLE hits remove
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
        db = self._connection()
        needle_hash = hashlib.sha256(needle.encode("utf-8")).hexdigest()
        precise_target = f"{base_target}#{needle_hash[:8]}"
        with self._lock:
            rows = db.execute(
                "SELECT id, target, content FROM facts WHERE hash=? OR target=?",
                (needle_hash, precise_target),
            ).fetchall()
            match = "exact"
            gone = [(r[0], r[1], r[2]) for r in rows]
            if not gone:
                match = "substring"
                rows = db.execute(
                    "SELECT id, target, content FROM facts WHERE instr(content, ?) > 0",
                    (needle,),
                ).fetchall()
                gone = [(r[0], r[1], r[2]) for r in rows]
                if len(gone) > 1:
                    candidates = [
                        {
                            "id": i,
                            "target": t or f"{_FACT_PREFIX}{i}",
                            "snippet": c[:80],
                        }
                        for i, t, c in gone
                    ]
                    return {
                        "status": "ambiguous",
                        "needle": needle,
                        "match": "substring",
                        "removed": 0,
                        "rows": [],
                        "candidates": candidates,
                    }
            if gone:
                db.executemany(
                    "DELETE FROM facts WHERE id=?", [(i,) for i, _t, _c in gone]
                )
                self._fts_rebuild()  # cold path: rebuild after a batch delete
                db.commit()
        report_rows = [
            {"target": t or f"{_FACT_PREFIX}{i}", "content": c[:80]}
            for i, t, c in gone
        ]
        if not gone:
            return {
                "status": "not_found",
                "needle": needle,
                "match": match,
                "removed": 0,
                "rows": [],
            }
        return {
            "status": "removed",
            "needle": needle,
            "match": match,
            "removed": len(gone),
            "rows": report_rows,
        }

    # ── card ──

    def card_modes(self) -> tuple[str, ...]:
        return ("fts", "pointers")
