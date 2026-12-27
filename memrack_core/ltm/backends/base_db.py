"""base_db.py — built-in "base-db" backend, the stdlib floor of the rack.

SQLite-only store (facts + pointers + FTS5), zero external dependencies:
no vector engine, no network, no wiki requirement. Works solo — one backend
is the whole rack (the degradation law). The schema is intentional as-is;
see docs/schema-base-db.md.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import sqlite3
import stat
from contextlib import contextmanager
from pathlib import Path

from memrack_core.kernel.contracts import WRITE_KINDS, utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import (
    PathEscapeError,
    PathLawError,
    assert_scope_contained,
    assert_store_fd_current,
    default_hermes_home,
    open_scope_dirs,
    scope_paths,
)
from ..sdk import MemrackBackend

__all__ = ["BaseDbBackend", "export_backend"]

_LOG = get_logger("ltm.base_db")
_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")
_FACT_ID_TARGET_RE = re.compile(r"^base-db:(\d+)$")
_POINTER_CANONICAL_RE = re.compile(r"^#(\d+)$")
_LEGACY_POINTER_RE = re.compile(r"^(.+)#(\d+)$")
_MAX_SQLITE_INT = 2**63 - 1
_POINTER_PREFIX = "pointer:"
_FACT_PREFIX = "base-db:"

# DDL statements run one by one inside an explicit transaction:
# `executescript()` implicitly commits pending work, which would leave a
# failed schema initialization partially applied.
_SCHEMA_STATEMENTS = (
    "CREATE TABLE IF NOT EXISTS facts ("
    " id INTEGER PRIMARY KEY AUTOINCREMENT, ts TEXT NOT NULL, kind TEXT NOT NULL,"
    " content TEXT NOT NULL, target TEXT, source TEXT NOT NULL, session_id TEXT,"
    " hash TEXT NOT NULL, hits INTEGER NOT NULL DEFAULT 0, meta TEXT)",
    "CREATE UNIQUE INDEX IF NOT EXISTS fa_hash ON facts(hash)",
    "CREATE TABLE IF NOT EXISTS fact_owners ("
    " fact_id INTEGER NOT NULL, owner TEXT NOT NULL, PRIMARY KEY (fact_id, owner))",
    "CREATE TABLE IF NOT EXISTS pointers ("
    " id INTEGER PRIMARY KEY, subject TEXT NOT NULL, location TEXT NOT NULL,"
    " kind TEXT, ts TEXT NOT NULL, checked TEXT, target TEXT)",
    "CREATE UNIQUE INDEX IF NOT EXISTS pointers_target"
    " ON pointers(target) WHERE target IS NOT NULL",
    "CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5("
    " content, content='facts', content_rowid='id')",
    "CREATE VIRTUAL TABLE IF NOT EXISTS pointers_fts USING fts5("
    " subject, location, content='pointers', content_rowid='id')",
)


def _safe_match(query, columns) -> str:
    """Safe fts5 MATCH fragment: tokens quoted individually; passthrough only
    for a real leading `word:` naming a column; one column OR-links tokens,
    multiple columns AND inside a column and OR across columns."""
    text = (query or "").strip().replace('"', "")
    prefix = _COLUMN_PREFIX_RE.match(text)
    if prefix and prefix.group(1) in columns:
        return text
    tokens = [t for t in _TOKEN_SPLIT_RE.split(text) if t]
    quoted = [f'"{t}"' for t in tokens]
    if not quoted:
        return ""
    if len(columns) > 1:
        return " OR ".join(f"{c}:({' '.join(quoted)})" for c in columns)
    return " OR ".join(quoted)


def _discard_connection(db, owner) -> None:
    """Make a connection whose ROLLBACK failed unusable (close + forget it)."""
    if owner is not None and getattr(owner, "_db", None) is db:
        owner._db = None
        owner._poisoned = True
    try:
        db.close()
    except sqlite3.Error as exc:
        _LOG.error("base-db failed to close poisoned connection: %s", exc)


@contextmanager
def _transaction(db, owner=None):
    """Explicit write transaction: commit on exit; any failure rolls back.

    COMMIT runs inside the try so a failed COMMIT still triggers ROLLBACK; a
    failed ROLLBACK discards (poisons) the connection."""
    db.execute("BEGIN IMMEDIATE")
    try:
        yield db
        if db.in_transaction:
            db.execute("COMMIT")
    except BaseException:
        if db.in_transaction:
            try:
                db.execute("ROLLBACK")
            except sqlite3.Error:
                _LOG.error(
                    "base-db rollback failed after write error — discarding connection"
                )
                _discard_connection(db, owner)
        raise


def _validate_text(value, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"invalid {what} {value!r} (expected str)")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid {what}: not UTF-8 encodable ({exc})") from exc
    return value


def _validate_write(kind, content):
    # Frozen contract: kind is {"explicit", "curated"}; the Flow layer
    # normalizes legacy "curation" — a backend accepting it hides a bug.
    if not isinstance(kind, str) or kind not in WRITE_KINDS:
        raise ValueError(f"invalid write kind {kind!r} (expected one of {list(WRITE_KINDS)})")
    if not isinstance(content, str):
        raise ValueError(f"invalid content {content!r} (expected a non-empty str)")
    text = content.strip()
    if not text:
        raise ValueError("empty content")
    try:
        text.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid content: not UTF-8 encodable ({exc})") from exc
    return kind, text


def _validate_tags(tags) -> list[str]:
    if tags is None:
        return []
    if not isinstance(tags, list) or not all(isinstance(t, str) for t in tags):
        raise ValueError(f"invalid tags {tags!r} (expected list[str] or None)")
    return list(tags)


def _validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1 or k > _MAX_SQLITE_INT:
        raise ValueError(
            f"invalid search limit k {k!r} (expected a positive int within SQLite range)"
        )
    return k


def _content_hash(content) -> str | None:
    if not isinstance(content, str):
        return None
    try:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None


def _allocate_pointer_target(db, row_id: int, location: str) -> str:
    """Collision-safe stored target: bare location for the first row, else #id.

    Reserved shapes (`#<id>`, `<loc>#<id>`) never take the bare form; the
    stored target is delivered verbatim and resolved by exact target lookup."""
    reserved = (
        _POINTER_CANONICAL_RE.match(location) is not None
        or _LEGACY_POINTER_RE.match(location) is not None
    )
    candidates = []
    if isinstance(location, str) and location and not reserved:
        first = db.execute(
            "SELECT id FROM pointers WHERE location=? ORDER BY id LIMIT 1", (location,)
        ).fetchone()
        if first is not None and first[0] == row_id:
            candidates.append(f"{_POINTER_PREFIX}{location}")
    base = f"{_POINTER_PREFIX}#{row_id}"
    candidates.append(base)
    suffix = 1
    while True:
        for candidate in candidates:
            if db.execute(
                "SELECT 1 FROM pointers WHERE target=? LIMIT 1", (candidate,)
            ).fetchone() is None:
                return candidate
        candidates = [f"{base}~{suffix}"]
        suffix += 1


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
        self._poisoned = False

    # ── lifecycle ──

    @staticmethod
    def _entry_open_error(name: str, exc: OSError) -> PathLawError:
        if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR):
            return PathEscapeError(
                f"symlinked or non-regular database entry not allowed: {name}"
            )
        return PathLawError(f"cannot open database entry {name}: {exc}")

    def _open_db_entry(self, store_fd: int, name: str) -> tuple[int, bool]:
        """Open (creating when absent) the db entry; returns (fd, created)."""
        flags = os.O_RDWR | os.O_NOFOLLOW
        try:
            return os.open(
                name, flags | os.O_CREAT | os.O_EXCL, 0o600, dir_fd=store_fd
            ), True
        except FileExistsError:
            pass
        except OSError as exc:
            raise self._entry_open_error(name, exc) from exc
        try:
            return os.open(name, flags, dir_fd=store_fd), False
        except OSError as exc:
            raise self._entry_open_error(name, exc) from exc

    @staticmethod
    def _discard_created(store_fd: int, db_name: str) -> None:
        """Remove a database this initializer exclusively created (O_EXCL)."""
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                os.unlink(db_name + suffix, dir_fd=store_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                _LOG.warning("base-db cleanup failed for %s%s: %s", db_name, suffix, exc)

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        home = Path(hermes_home) if hermes_home else default_hermes_home()
        paths = scope_paths(home)
        with self._lock:
            assert_scope_contained(paths)
            store_fd = open_scope_dirs(paths)
            conn = None
            created = False
            db_name = paths.memrack_db.name
            try:
                db_fd, created = self._open_db_entry(store_fd, db_name)
                try:
                    if not stat.S_ISREG(os.fstat(db_fd).st_mode):
                        raise PathLawError(
                            f"database entry is not a regular file: {db_name}"
                        )
                finally:
                    os.close(db_fd)
                try:
                    conn = sqlite3.connect(
                        f"file:/proc/self/fd/{store_fd}/{db_name}?mode=rw",
                        uri=True, check_same_thread=False, timeout=5.0,
                        isolation_level=None,
                    )
                except BaseException:
                    # A swapped ancestor explains the failure: fail closed with
                    # the path-law error instead of the connect error.
                    assert_store_fd_current(store_fd, paths)
                    raise
                assert_store_fd_current(store_fd, paths)
                with _transaction(conn):
                    for statement in _SCHEMA_STATEMENTS:
                        conn.execute(statement)
                conn.execute("PRAGMA journal_mode=WAL")
                conn.execute("PRAGMA busy_timeout=3000")
                # Open WAL/SHM fds while the pinned store path is valid; a later
                # ancestor rename cannot redirect sidecar lookup.
                with _transaction(conn):
                    pass
                self._enforce_db_mode(store_fd, db_name)
                assert_store_fd_current(store_fd, paths)
            except BaseException:
                if conn is not None:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                if created:
                    self._discard_created(store_fd, db_name)
                raise
            finally:
                os.close(store_fd)
            old = self._db
            self._db, self._path, self._poisoned = conn, paths.memrack_db, False
            if old is not None:
                try:
                    old.close()
                except sqlite3.Error:
                    _LOG.warning("base-db old connection close failed")

    def _enforce_db_mode(self, store_fd: int, name: str) -> None:
        try:
            fd = os.open(name, os.O_RDONLY | os.O_NOFOLLOW, dir_fd=store_fd)
        except OSError as exc:
            raise PathLawError(f"cannot open database file {name}: {exc}") from exc
        try:
            os.fchmod(fd, 0o600)
        except OSError as exc:
            _LOG.warning("memrack chmod failed for %s: %s", name, exc)
        finally:
            os.close(fd)

    def shutdown(self) -> None:
        with self._lock:
            if self._db is not None:
                try:
                    self._db.close()
                except sqlite3.Error:
                    _LOG.warning("base-db connection close failed")
                finally:
                    self._db = None
            self._poisoned = False

    @property
    def db_path(self) -> Path | None:
        return self._path

    def _connection(self) -> sqlite3.Connection:
        if self._db is not None:
            return self._db
        if self._poisoned:
            raise RuntimeError(
                "base-db connection was discarded after a failed rollback;"
                " initialize() again"
            )
        raise RuntimeError("base-db backend is not initialized")

    def _fts_rebuild(self, db) -> None:
        """Index refresh in a pass after a write batch (cold paths only)."""
        db.execute("INSERT INTO facts_fts(facts_fts) VALUES('rebuild')")
        db.execute("INSERT INTO pointers_fts(pointers_fts) VALUES('rebuild')")

    # ── targets ──

    def _fact_target(self, db, row_id: int, stored_target) -> str:
        """Every delivered fact target resolves to exactly this row."""
        if (isinstance(stored_target, str) and stored_target
                and not stored_target.startswith(_POINTER_PREFIX)):
            match = _FACT_ID_TARGET_RE.match(stored_target)
            if match is None or int(match.group(1)) == row_id:
                count = db.execute(
                    "SELECT COUNT(*) FROM facts WHERE target=?", (stored_target,)
                ).fetchone()[0]
                if count == 1:
                    return stored_target
        return f"{_FACT_PREFIX}{row_id}"

    def _choose_fact_target(self, db, row_id: int, target_hint) -> str:
        hint = target_hint.strip() if isinstance(target_hint, str) else ""
        if (hint and not hint.startswith(_POINTER_PREFIX)
                and _FACT_ID_TARGET_RE.match(hint) is None):
            taken = db.execute(
                "SELECT 1 FROM facts WHERE target=? AND id<>? LIMIT 1", (hint, row_id)
            ).fetchone()
            if taken is None:
                return hint
        return f"{_FACT_PREFIX}{row_id}"

    # ── write ──

    def write(self, kind, content, *, tags=None, target_hint=None, session_id="") -> dict:
        kind, text = _validate_write(kind, content)
        tag_list = _validate_tags(tags)
        hint = None if target_hint is None else _validate_text(target_hint, "target_hint")
        session = _validate_text(session_id, "session_id")
        with self._lock:
            db = self._connection()
            with _transaction(db, owner=self):
                return self._write_fact_db(
                    db, kind, text, tags=tag_list, target_hint=hint,
                    session_id=session, source="write",
                )

    def _write_fact_db(self, db, kind, content, *, tags=None, target_hint=None,
                       session_id="", source="write") -> dict:
        text = content.strip()
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = json.dumps({"tags": list(tags or [])}, ensure_ascii=False)
        now = utc_now_iso()
        cur = db.execute(
            "INSERT OR IGNORE INTO facts(ts, kind, content, target, source,"
            " session_id, hash, hits, meta) VALUES(?,?,?,NULL,?,?,?,0,?)",
            (now, kind, text, source, session_id, digest, meta),
        )
        if cur.rowcount == 0:  # dedupe hit — existing row wins, owner added
            row = db.execute(
                "SELECT id, target, ts FROM facts WHERE hash=?", (digest,)
            ).fetchone()
            db.execute(
                "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
                (row[0], source),
            )
            return {"status": "duplicate", "id": row[0],
                    "target": self._fact_target(db, row[0], row[1]), "ts": row[2]}
        rowid = cur.lastrowid
        target = self._choose_fact_target(db, rowid, target_hint)
        db.execute("UPDATE facts SET target=? WHERE id=?", (target, rowid))
        db.execute(
            "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
            (rowid, source),
        )
        # hot path: incrementally index the ONE new row (external-content FTS5);
        # 'rebuild' stays on cold paths (remove / pointer)
        db.execute("INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (rowid, text))
        return {"status": "stored", "id": rowid, "target": target, "ts": now}

    def write_pointer(self, subject, location, kind=None) -> None:
        if not isinstance(subject, str) or not isinstance(location, str):
            raise ValueError("pointer needs subject AND location")
        subject = _validate_text(subject, "pointer subject").strip()
        location = _validate_text(location, "pointer location").strip()
        if kind is not None:
            kind = _validate_text(kind, "pointer kind")
        if not (subject and location):
            raise ValueError("pointer needs subject AND location")
        now = utc_now_iso()
        with self._lock:
            db = self._connection()
            with _transaction(db, owner=self):
                cur = db.execute(
                    "INSERT INTO pointers(subject, location, kind, ts, checked)"
                    " VALUES(?,?,?,?,'')",
                    (subject, location, kind, now),
                )
                target = _allocate_pointer_target(db, cur.lastrowid, location)
                db.execute(
                    "UPDATE pointers SET target=? WHERE id=?", (target, cur.lastrowid)
                )
                self._fts_rebuild(db)

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        if mode not in ("fts", "pointers"):
            raise ValueError(
                f"this engine carries mode {mode!r} not (modes: {list(self.card_modes())})"
            )
        _validate_k(k)
        if not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        _validate_text(session_id, "session_id")
        text = query.strip()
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

    @staticmethod
    def _merge_fact_rows(primary, extra, k):
        merged, seen = [], set()
        for row in list(primary) + list(extra):
            if row[0] in seen:
                continue
            seen.add(row[0])
            merged.append(row)
            if len(merged) >= k:
                break
        return merged

    def _search_facts(self, db, text, k) -> list[dict]:
        sql = (
            "SELECT facts.id, facts.content, facts.target, facts.ts, facts.hits"
            " FROM facts_fts JOIN facts ON facts.id = facts_fts.rowid"
            " WHERE facts_fts MATCH ?"
        )
        exact_sql = (
            "SELECT id, content, target, ts, hits FROM facts"
            " WHERE content=? ORDER BY id LIMIT ?"
        )
        fragment = _safe_match(text, ("content",))
        if fragment:
            rows = self._match_rows(db, "facts_fts", sql, fragment, text, k)
            if rows:
                # Read-your-write: a stored fact is always found by its own full
                # content, even when the parsed query matches other rows instead.
                exact = db.execute(exact_sql, (text, k)).fetchall()
                return self._format_fact_rows(db, self._merge_fact_rows(exact, rows, k))
        # MATCH failed (unparsable literal such as an embedded NUL) or matched
        # nothing: exact-content lookup must still answer.
        try:
            exact = db.execute(exact_sql, (text, k)).fetchall()
            rows = db.execute(
                "SELECT id, content, target, ts, hits FROM facts"
                " WHERE instr(content, ?) > 0 ORDER BY id LIMIT ?",
                (text, k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            _LOG.error("base-db fts unusable: %s", exc)
            return []
        return self._format_fact_rows(db, self._merge_fact_rows(exact, rows, k))

    def _format_fact_rows(self, db, rows) -> list[dict]:
        return [
            {"backend": self.name, "kind": "fact", "id": r[0], "rank": i + 1,
             "content": r[1], "target": self._fact_target(db, r[0], r[2]),
             "ts": r[3], "hits": r[4]}
            for i, r in enumerate(rows)
        ]

    def _search_pointers(self, db, text, k) -> list[dict]:
        sql = (
            "SELECT pointers.id AS pid, pointers.target AS target,"
            " pointers_fts.subject AS subject, pointers_fts.location AS location,"
            " pointers.ts AS ts FROM pointers_fts"
            " JOIN pointers ON pointers.id = pointers_fts.rowid"
            " WHERE pointers_fts MATCH ?"
        )
        fragment = _safe_match(text, ("subject", "location"))
        if fragment:
            rows = self._match_rows(db, "pointers_fts", sql, fragment, text, k)
            if rows:
                return self._format_pointer_rows(rows)
        # MATCH failed or matched nothing: fall back to the literal substring
        try:
            rows = db.execute(
                "SELECT id, target, subject, location, ts FROM pointers"
                " WHERE instr(subject, ?) > 0 OR instr(location, ?) > 0"
                " ORDER BY id LIMIT ?",
                (text, text, k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            _LOG.error("base-db fts unusable: %s", exc)
            return []
        return self._format_pointer_rows(rows)

    def _format_pointer_rows(self, rows) -> list[dict]:
        return [
            {"backend": self.name, "kind": "pointer", "rank": i + 1,
             "content": f"{r[2]} -> {r[3]}", "ts": r[4],
             "target": r[1] or f"{_POINTER_PREFIX}#{r[0]}"}
            for i, r in enumerate(rows)
        ]

    # ── get ──

    def get(self, target) -> dict | None:
        if not isinstance(target, str) or not target:
            return None
        with self._lock:
            db = self._connection()
            if target.startswith(_POINTER_PREFIX):
                return self._get_pointer(db, target)
            return self._get_fact(db, target)

    def _get_fact(self, db, target: str) -> dict | None:
        match = _FACT_ID_TARGET_RE.match(target)
        sql = "SELECT id, kind, content, target, ts, hits FROM facts"
        if match:
            row_id = int(match.group(1))
            if row_id > _MAX_SQLITE_INT:
                raise ValueError(f"invalid fact target {target!r}")
            row = db.execute(sql + " WHERE id=?", (row_id,)).fetchone()
        else:
            row = db.execute(
                sql + " WHERE target=? ORDER BY id LIMIT 1", (target,)
            ).fetchone()
        if row is None:
            return None
        fact_id, _kind, content, row_target, ts, hits = row
        return {"target": self._fact_target(db, fact_id, row_target), "kind": "fact",
                "content": content, "rev": None, "ts": ts, "hits": hits}

    def _get_pointer(self, db, target: str) -> dict | None:
        rest = target[len(_POINTER_PREFIX):]
        if not rest:
            return None
        canonical = _POINTER_CANONICAL_RE.match(rest)
        if canonical is not None and int(canonical.group(1)) > _MAX_SQLITE_INT:
            raise ValueError(f"invalid pointer target {target!r}")
        row = db.execute(
            "SELECT id, target, subject, location, ts FROM pointers WHERE target=?",
            (target,),
        ).fetchone()
        if row is None:
            return None
        pid, stored, subject, location, ts = row
        return {"target": stored or f"{_POINTER_PREFIX}#{pid}", "kind": "pointer",
                "content": f"{subject} -> {location}", "rev": None, "ts": ts, "hits": 0}

    # ── heat ──

    def touch(self, ids) -> int:
        if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
            raise ValueError(f"invalid touch ids {ids!r} (expected an iterable of int ids)")
        int_ids = [
            i for i in ids if isinstance(i, int) and not isinstance(i, bool)
            and 0 < i <= _MAX_SQLITE_INT
        ]
        touched = 0
        with self._lock:
            db = self._connection()
            if not int_ids:
                return 0
            with _transaction(db, owner=self):
                for i in int_ids:
                    cur = db.execute("UPDATE facts SET hits=hits+1 WHERE id=?", (i,))
                    touched += max(cur.rowcount, 0)
        return touched

    # ── provider hooks ──

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        # The target identifies THE ENTRY, not the file: every mirrored write
        # gets a per-entry target (hash8 suffix) so RRF merge and remove stay
        # scoped to one entry.
        if target is not None:
            target = _validate_text(target, "memory target")
        session = _validate_text(session_id, "session_id")
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError(f"invalid metadata {metadata!r} (expected dict or None)")
        base_target = f"builtin:{target or 'memory'}"
        previous_raw = (metadata or {}).get("previous_content")
        if previous_raw is not None and not isinstance(previous_raw, str):
            raise ValueError(f"invalid previous_content {previous_raw!r} (expected str)")
        previous = (previous_raw or "").strip()
        if action in ("add", "patch", "replace"):
            _validate_write("explicit", content)
            raw_content = content if isinstance(content, str) else ""
            entry_hash = hashlib.sha256(raw_content.encode("utf-8")).hexdigest()[:8]
            with self._lock:
                db = self._connection()
                with _transaction(db, owner=self):
                    if previous and action in ("patch", "replace"):
                        # patch/replace respect previous_content: the old entry
                        # leaves and the edited entry arrives in ONE transaction
                        removal = self._remove_facts_db(db, previous, base_target)
                        if removal["status"] == "ambiguous":
                            return removal
                    return self._write_fact_db(
                        db, "explicit", content,
                        tags=[action] if action not in ("add",) else None,
                        target_hint=f"{base_target}#{entry_hash}",
                        session_id=session, source=base_target,
                    )
        if action == "remove":
            fallback = content.strip() if isinstance(content, str) else ""
            return self._remove_facts(previous or fallback, base_target)
        return {"status": "ignored", "reason": "unknown action %r" % action}

    def _remove_facts(self, needle, base_target) -> dict:
        with self._lock:
            db = self._connection()
            with _transaction(db, owner=self):
                return self._remove_facts_db(db, needle, base_target)

    @staticmethod
    def _removal_outcome(status, needle, match, removed=0, rows=None, **extra):
        return {"status": status, "needle": needle, "match": match,
                "removed": removed, "rows": rows or [], **extra}

    def _remove_facts_db(self, db, needle, base_target) -> dict:
        """Remove by EXACT source-scoped identity first, else contained substring.

        Only rows OWNED by `base_target` are candidates (fact_owners is the
        ownership proof; a caller-chosen target hint never bestows it). Exact
        identity requires BOTH the content hash and the owner; a matching
        target string never qualifies a row whose content differs. Otherwise
        ONE owned substring hit removes that ownership; MULTIPLE hits remove
        NOTHING and return ambiguous candidates. The row itself is deleted only
        when no other owner remains."""
        needle = needle.strip() if isinstance(needle, str) else ""
        if not needle:
            return self._removal_outcome("not_found", needle, "none")
        needle_hash = hashlib.sha256(needle.encode("utf-8")).hexdigest()
        owned_sql = (
            "SELECT id, target, content FROM facts WHERE ({})"
            " AND EXISTS(SELECT 1 FROM fact_owners WHERE fact_id=facts.id AND owner=?)"
        )
        rows = db.execute(
            owned_sql.format("hash=? OR target=?"),
            (needle_hash, f"{base_target}#{needle_hash[:8]}", base_target),
        ).fetchall()
        # Content identity is the proof: a chosen target hint is not evidence.
        rows = [r for r in rows if _content_hash(r[2]) == needle_hash]
        match = "exact"
        if not rows:
            match = "substring"
            rows = db.execute(
                owned_sql.format("instr(content, ?) > 0") + " ORDER BY id",
                (needle, base_target),
            ).fetchall()
        if len(rows) > 1:
            candidates = [
                {"id": i, "target": self._fact_target(db, i, t), "snippet": c[:80]}
                for i, t, c in rows
            ]
            return self._removal_outcome(
                "ambiguous", needle, match, candidates=candidates
            )
        if not rows:
            return self._removal_outcome("not_found", needle, match)
        i, t, c = rows[0]
        report_rows = [{"target": self._fact_target(db, i, t), "content": c[:80]}]
        db.execute("DELETE FROM fact_owners WHERE fact_id=? AND owner=?", (i, base_target))
        still_owned = db.execute(
            "SELECT 1 FROM fact_owners WHERE fact_id=? LIMIT 1", (i,)
        ).fetchone()
        if still_owned is None:
            db.execute("DELETE FROM facts WHERE id=?", (i,))
            db.execute("DELETE FROM fact_owners WHERE fact_id=?", (i,))
            self._fts_rebuild(db)  # cold path: rebuild after a batch delete
        return self._removal_outcome("removed", needle, match, 1, report_rows)

    # ── card ──

    def card_modes(self) -> tuple[str, ...]:
        return ("fts", "pointers")


def export_backend() -> BaseDbBackend:
    """Registry entry point: one base-db built-in instance."""
    return BaseDbBackend()
