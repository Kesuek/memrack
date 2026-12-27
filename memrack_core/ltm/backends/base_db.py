"""base_db.py — built-in "base-db" backend, the stdlib floor of the rack.

SQLite-only store (facts + pointers + FTS5), zero external dependencies:
no vector engine, no network, no wiki requirement. Works solo — one backend
is the whole rack (the degradation law). The schema is intentional as-is;
see docs/schema-base-db.md.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import sqlite3
from contextlib import contextmanager
from pathlib import Path

from memrack_core.kernel.contracts import WRITE_KINDS, utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import (
    PathLawError,
    assert_scope_contained,
    assert_store_fd_current,
    default_hermes_home,
    open_scope_dirs,
    scope_paths,
)
from ..sdk import MemrackBackend

__all__ = ["BaseDbBackend"]

_LOG = get_logger("ltm.base_db")
_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")
_FACT_ID_TARGET_RE = re.compile(r"^base-db:(\d+)$")
_OWNER_HASH_SUFFIX_RE = re.compile(r"^[0-9a-f]{8}$")
_POINTER_CANONICAL_RE = re.compile(r"^#(\d+)$")
_LEGACY_POINTER_RE = re.compile(r"^(.+)#(\d+)$")
_MAX_SQLITE_INT = 2**63 - 1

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
CREATE TABLE IF NOT EXISTS fact_owners (
  fact_id INTEGER NOT NULL,
  owner   TEXT NOT NULL,
  PRIMARY KEY (fact_id, owner)
);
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
_EXPLICIT_OWNER = "write"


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
    """Explicit write transaction: commit on exit; any failure rolls back.

    COMMIT runs inside the try: a failed COMMIT (authorizer deny, SQLITE_BUSY,
    I/O error) still triggers ROLLBACK, so the connection never stays in an
    open transaction and reads never see a failed row. The original exception
    is preserved even if ROLLBACK itself fails.
    """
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
                _LOG.error("base-db rollback failed after write error")
        raise


def _validate_text(value, what: str) -> str:
    if not isinstance(value, str):
        raise ValueError(f"invalid {what} {value!r} (expected str)")
    try:
        value.encode("utf-8")
    except UnicodeEncodeError as exc:
        raise ValueError(f"invalid {what}: not UTF-8 encodable ({exc})") from exc
    return value


def _validate_session_id(session_id) -> str:
    return _validate_text(session_id, "session_id")


def _validate_target_hint(target_hint):
    if target_hint is None:
        return None
    return _validate_text(target_hint, "target_hint")


def _validate_write(kind, content):
    # Frozen contract: kind is exactly {"explicit", "curated"} — the Flow layer
    # normalizes legacy vocabulary ("curation" -> "curated"); a backend that
    # silently accepts it would hide an un-normalized Flow.
    if not isinstance(kind, str) or kind not in WRITE_KINDS:
        raise ValueError(
            f"invalid write kind {kind!r} (expected one of {list(WRITE_KINDS)})"
        )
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
    if (
        isinstance(k, bool)
        or not isinstance(k, int)
        or k < 1
        or k > _MAX_SQLITE_INT
    ):
        raise ValueError(
            f"invalid search limit k {k!r} (expected a positive int within SQLite range)"
        )
    return k


def _legacy_mirror_owner(target, content) -> str | None:
    """Exact legacy mirror identity: `builtin:<src>#<8hex of content>`.

    The suffix must be the first 8 hex chars of sha256(content) — a target
    hint alone (or an 8-char collision on unrelated content) never bestows a
    mirror owner. Sources containing '#' stay distinct (`builtin:memory#archive`).
    """
    if not isinstance(target, str) or not target.startswith("builtin:"):
        return None
    if not isinstance(content, str):
        return None
    idx = target.rfind("#")
    if idx <= len("builtin:"):
        return None
    suffix = target[idx + 1:]
    if not _OWNER_HASH_SUFFIX_RE.match(suffix):
        return None
    digest = hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    if suffix != digest:
        return None
    return target[:idx]


def _content_hash(content) -> str | None:
    if not isinstance(content, str):
        return None
    try:
        return hashlib.sha256(content.encode("utf-8")).hexdigest()
    except UnicodeEncodeError:
        return None


def _legacy_owners(target, content, source) -> set[str]:
    """Conservative owner set for a row written before `fact_owners` existed.

    The old schema cannot tell every mirror row from an explicit one:
    - the first writer generation sent mirrors through the ordinary write path
      (`source='write'`, arbitrary `target_hint`) so a `write`-sourced row with
      a content-derived `builtin:<src>#<hash8>` target is ambiguous;
    - the second recorded mirrors as `source='builtin:<src>'`, while explicit
      facts kept `source='write'` and any target hint.
    Policy: preserve explicit data conservatively and never invent exclusive
    mirror ownership. A non-`write` source is the exact mirror identity the old
    mirror writer recorded (that owner only). A `source='write'` row always
    keeps `write`, so no mirror operation can delete it; when its target is the
    exact content-derived mirror target the mirror claim `<src>` is recorded
    alongside, and a mirror remove retracts only its own claim.
    """
    src = source.strip() if isinstance(source, str) else ""
    if src and src != _EXPLICIT_OWNER:
        return {src}
    mirror = _legacy_mirror_owner(target, content)
    if mirror is not None:
        return {_EXPLICIT_OWNER, mirror}
    return {_EXPLICIT_OWNER}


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
            # Directory traversal is dir_fd + O_NOFOLLOW (race-safe); the pinned
            # store dir fd keeps the validated inode across connect. Once the
            # verified store directory is opened, its entries are trusted: an
            # actor able to mutate entries inside the 0700 store dir has the
            # same access as the database itself (trusted-directory threat model).
            store_fd = open_scope_dirs(paths)
            try:
                assert_store_fd_current(store_fd, paths)
                db_path = paths.memrack_db
                db_existed = self._entry_exists(store_fd, db_path.name)
                try:
                    conn = sqlite3.connect(
                        f"/proc/self/fd/{store_fd}/{db_path.name}",
                        check_same_thread=False,
                        timeout=5.0,
                        isolation_level=None,
                    )
                except BaseException as exc:
                    try:
                        assert_store_fd_current(store_fd, paths)
                    except PathLawError as escape:
                        raise escape from exc
                    if not db_existed:
                        self._discard_scope_entries(store_fd, db_path.name)
                    raise
                try:
                    # connect is a swap window (sqlite resolves the path once):
                    # re-verify the whole chain before any schema/SQL runs.
                    assert_store_fd_current(store_fd, paths)
                    conn.executescript(_SCHEMA)
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA busy_timeout=3000")
                    self._migrate_fact_owners(conn)
                    self._enforce_db_mode(store_fd, db_path.name)
                    # fail closed before publishing: a scope swap during schema
                    # or migration never hands out a live connection.
                    assert_store_fd_current(store_fd, paths)
                except BaseException:
                    conn.close()
                    if not db_existed:
                        self._discard_scope_entries(store_fd, db_path.name)
                    raise
            finally:
                os.close(store_fd)
            old = self._db
            self._db = conn
            self._path = db_path
            if old is not None:
                try:
                    old.close()
                except sqlite3.Error:
                    _LOG.warning("base-db old connection close failed")

    @staticmethod
    def _entry_exists(store_fd: int, name: str) -> bool:
        try:
            os.stat(name, dir_fd=store_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise PathLawError(f"cannot stat scope entry {name!r}: {exc}") from exc
        return True

    @staticmethod
    def _discard_scope_entries(store_fd: int, name: str) -> None:
        """Remove store files this initialize call created before failing closed.

        The pinned fd addresses the validated store inode, so cleanup deletes
        exactly the files this run created (database + WAL/SHM/journal) and
        leaves no database behind after an aborted scope swap.
        """
        for suffix in ("", "-wal", "-shm", "-journal"):
            try:
                os.unlink(name + suffix, dir_fd=store_fd)
            except FileNotFoundError:
                continue
            except OSError as exc:
                _LOG.warning("base-db cleanup failed for %s%s: %s", name, suffix, exc)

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

    def _migrate_fact_owners(self, db: sqlite3.Connection) -> None:
        """Backfill per-row owners for stores written before fact_owners existed.

        Legacy ownership is irrecoverable in full: the first writer generation
        stored mirrors through the ordinary write path (`source='write'`) and
        explicit facts could carry any target hint, so a `write`-sourced row
        with a `builtin:<src>#<hash8>` target is ambiguous. Conservative policy
        (see `_legacy_owners`): a non-`write` source keeps its exact mirror
        identity; a `source='write'` row always keeps `write` (explicit data is
        never deletable by a mirror remove) and only records the mirror claim
        alongside. Ownership duplicates the old schema lost cannot be
        reconstructed and stay single-owner. Idempotent.
        """
        with _transaction(db):
            rows = db.execute(
                "SELECT f.id, f.content, f.target, f.source FROM facts f"
                " WHERE NOT EXISTS ("
                "   SELECT 1 FROM fact_owners o WHERE o.fact_id=f.id)"
            ).fetchall()
            for fact_id, content, target, source in rows:
                for owner in sorted(_legacy_owners(target, content, source)):
                    db.execute(
                        "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
                        (fact_id, owner),
                    )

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
        """Stable pointer target derived from identity, never from row counts.

        The earliest row for a location keeps the legacy `pointer:<location>`
        form (stable under future inserts because id order does not change);
        every other row — duplicate locations, `#digits` locations and
        locations whose bare form would read as a legacy `loc#id` target —
        gets the canonical `pointer:#<id>` form.
        """
        canonical = f"{_POINTER_PREFIX}#{pointer_id}"
        if (
            isinstance(location, str)
            and location
            and _POINTER_CANONICAL_RE.match(location) is None
            and _LEGACY_POINTER_RE.match(location) is None
        ):
            first = db.execute(
                "SELECT id FROM pointers WHERE location=? ORDER BY id LIMIT 1",
                (location,),
            ).fetchone()
            if first is not None and first[0] == pointer_id:
                return f"{_POINTER_PREFIX}{location}"
        return canonical

    # ── write ──

    def write(self, kind, content, *, tags=None, target_hint=None, session_id="") -> dict:
        kind, text = _validate_write(kind, content)
        tag_list = _validate_tags(tags)
        hint = _validate_target_hint(target_hint)
        session = _validate_session_id(session_id)
        with self._lock:
            db = self._connection()
            with _transaction(db):
                return self._write_fact_db(
                    db,
                    kind,
                    text,
                    tags=tag_list,
                    target_hint=hint,
                    session_id=session,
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
        tag_list = _validate_tags(tags)
        hint = _validate_target_hint(target_hint)
        session = _validate_session_id(session_id)
        digest = hashlib.sha256(text.encode("utf-8")).hexdigest()
        meta = json.dumps({"tags": tag_list}, ensure_ascii=False)
        now = utc_now_iso()
        cur = db.execute(
            "INSERT OR IGNORE INTO facts(ts, kind, content, target, source,"
            " session_id, hash, hits, meta) VALUES(?,?,?,NULL,?,?,?,0,?)",
            (now, kind, text, source, session, digest, meta),
        )
        if cur.rowcount == 0:  # dedupe hit — existing row wins, owner added
            row = db.execute(
                "SELECT id, target, ts FROM facts WHERE hash=?", (digest,)
            ).fetchone()
            db.execute(
                "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
                (row[0], source),
            )
            return {
                "status": "duplicate",
                "id": row[0],
                "target": self._fact_target(db, row[0], row[1]),
                "ts": row[2],
            }
        rowid = cur.lastrowid
        target = self._choose_fact_target(db, rowid, hint)
        db.execute("UPDATE facts SET target=? WHERE id=?", (target, rowid))
        db.execute(
            "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
            (rowid, source),
        )
        # hot path: incrementally index the ONE new row (external-content FTS5);
        # 'rebuild' stays on cold paths (remove / pointer)
        db.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (rowid, text)
        )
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
        if not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        _validate_session_id(session_id)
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

    def _exact_fact_rows(self, db, text, k):
        return db.execute(
            "SELECT id, content, target, ts, hits FROM facts"
            " WHERE content=? ORDER BY id LIMIT ?",
            (text, k),
        ).fetchall()

    def _merge_fact_rows(self, primary, extra, k):
        merged = []
        seen = set()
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
            "SELECT facts.id, facts.content AS content, facts.target AS target,"
            " facts.ts AS ts, facts.hits AS hits FROM facts_fts"
            " JOIN facts ON facts.id = facts_fts.rowid"
            " WHERE facts_fts MATCH ?"
        )
        fragment = _safe_match(text, ("content",))
        if fragment:
            rows = self._match_rows(db, "facts_fts", sql, fragment, text, k)
            if rows:
                # Read-your-write: a stored fact is always found by its own
                # full content, even when that content looks like FTS syntax
                # and the parsed query matches other rows instead.
                exact = self._exact_fact_rows(db, text, k)
                return self._format_fact_rows(
                    db, self._merge_fact_rows(exact, rows, k)
                )
        # MATCH failed (unparsable literal such as an embedded NUL) or matched
        # nothing: exact-content lookup must still answer — read-your-write is
        # not conditional on the FTS parser accepting the literal.
        try:
            exact = self._exact_fact_rows(db, text, k)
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
            if rows:
                return self._format_pointer_rows(db, rows)
        # MATCH failed or matched nothing: fall back to the literal substring
        try:
            rows = db.execute(
                "SELECT id, subject, location, kind, ts FROM pointers"
                " WHERE instr(subject, ?) > 0 OR instr(location, ?) > 0"
                " ORDER BY id LIMIT ?",
                (text, text, k),
            ).fetchall()
        except sqlite3.OperationalError as exc:
            _LOG.error("base-db fts unusable: %s", exc)
            return []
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
            row_id = int(match.group(1))
            if row_id > _MAX_SQLITE_INT:
                raise ValueError(f"invalid fact target {target!r}")
            row = db.execute(
                "SELECT id, kind, content, target, ts, hits FROM facts WHERE id=?",
                (row_id,),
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
        candidates = self._pointer_candidates(db, rest)
        if not candidates:
            return None
        # A target that exactly one row still emits today (search() delivers
        # it) always resolves to that row: the round-trip law is unconditional.
        emitters = [
            row
            for row in candidates
            if self._pointer_target(db, row[0], row[2]) == target
        ]
        if len(emitters) == 1:
            row = emitters[0]
        elif not emitters and len(candidates) == 1:
            row = candidates[0]
        else:
            # Genuinely conflicting legacy alias (e.g. `pointer:loc#1`: row id 1
            # at location `loc` vs location `loc#1`, or `pointer:#1`: canonical
            # row 1 vs legacy bare location `#1`). Never silently return the
            # wrong row — refuse and log instead.
            _LOG.warning(
                "base-db pointer target %r is ambiguous across legacy aliases"
                " — refusing to guess",
                target,
            )
            return None
        pid, subject, location, ts = row
        return {
            "target": self._pointer_target(db, pid, location),
            "kind": "pointer",
            "content": f"{subject} -> {location}",
            "rev": None,
            "ts": ts,
            "hits": 0,
        }

    @staticmethod
    def _pointer_candidates(db, rest):
        """Every pointer row `pointer:<rest>` could denote (old and new scheme).

        - canonical `#<id>` names row id `<id>` (new scheme identity);
        - the bare form `pointer:<location>` names rows with that exact location;
        - the legacy duplicate form `pointer:<location>#<id>` names row `<id>`
          when its location is `<location>`.
        """
        found = {}

        def _add(row):
            if row is not None:
                found[row[0]] = row

        canonical = _POINTER_CANONICAL_RE.match(rest)
        if canonical is not None:
            pid = int(canonical.group(1))
            if pid > _MAX_SQLITE_INT:
                raise ValueError(f"invalid pointer target {_POINTER_PREFIX}{rest}")
            _add(
                db.execute(
                    "SELECT id, subject, location, ts FROM pointers WHERE id=?",
                    (pid,),
                ).fetchone()
            )
        else:
            split = _LEGACY_POINTER_RE.match(rest)
            if split is not None:
                owner_location, pid_text = split.group(1), split.group(2)
                if len(pid_text) <= 19 and int(pid_text) <= _MAX_SQLITE_INT:
                    _add(
                        db.execute(
                            "SELECT id, subject, location, ts FROM pointers"
                            " WHERE id=? AND location=? LIMIT 1",
                            (int(pid_text), owner_location),
                        ).fetchone()
                    )
        for row in db.execute(
            "SELECT id, subject, location, ts FROM pointers WHERE location=?",
            (rest,),
        ).fetchall():
            _add(row)
        return list(found.values())

    # ── heat ──

    def touch(self, ids) -> int:
        if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
            raise ValueError(
                f"invalid touch ids {ids!r} (expected an iterable of int ids)"
            )
        try:
            candidates = list(ids)
        except TypeError as exc:
            raise ValueError(
                f"invalid touch ids {ids!r} (expected an iterable of int ids)"
            ) from exc
        int_ids = [
            i
            for i in candidates
            if isinstance(i, int)
            and not isinstance(i, bool)
            and 0 < i <= _MAX_SQLITE_INT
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
        if target is not None:
            target = _validate_text(target, "memory target")
        session = _validate_session_id(session_id)
        if metadata is not None and not isinstance(metadata, dict):
            raise ValueError(f"invalid metadata {metadata!r} (expected dict or None)")
        base_target = f"builtin:{target or 'memory'}"
        previous_raw = (metadata or {}).get("previous_content")
        if previous_raw is not None and not isinstance(previous_raw, str):
            raise ValueError(
                f"invalid previous_content {previous_raw!r} (expected str)"
            )
        previous = (previous_raw or "").strip()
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
                        session_id=session,
                        source=base_target,
                    )
        if action == "remove":
            fallback = content.strip() if isinstance(content, str) else ""
            return self._remove_facts(previous or fallback, base_target)
        return {"status": "ignored", "reason": "unknown action %r" % action}

    def _remove_facts(self, needle, base_target) -> dict:
        with self._lock:
            db = self._connection()
            with _transaction(db):
                return self._remove_facts_db(db, needle, base_target)

    def _owners_for_row(self, db, fact_id, target, content, source) -> set[str]:
        rows = db.execute(
            "SELECT owner FROM fact_owners WHERE fact_id=?", (fact_id,)
        ).fetchall()
        if rows:
            return {r[0] for r in rows}
        return _legacy_owners(target, content, source)

    def _row_is_owned_by(self, db, row, base_target) -> bool:
        fact_id, target, content, source = row
        return base_target in self._owners_for_row(
            db, fact_id, target, content, source
        )

    def _remove_facts_db(self, db, needle, base_target) -> dict:
        """Remove by EXACT source-scoped identity first, else contained substring.

        Only rows OWNED by `base_target` are candidates; ownership comes from
        the fact_owners table or the conservative legacy derivation (never from
        a caller-chosen target hint alone). Exact identity requires BOTH the
        content hash (proof that the row holds the needle) AND the owner: a
        matching target string never qualifies a row whose content differs. A
        needle that matches nothing owned falls back to a contained substring
        search scoped to the same source: ONE hit removes that ownership and
        reports what went; MULTIPLE hits remove NOTHING and return ambiguous
        candidates. The fact row itself is deleted only when no other owner
        remains.
        """
        needle = needle.strip() if isinstance(needle, str) else ""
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
        # Content identity is the proof: a chosen target hint (or an old mirror
        # target that now belongs to other content) is not evidence by itself.
        rows = [r for r in rows if _content_hash(r[2]) == needle_hash]
        match = "exact"
        owned = [r for r in rows if self._row_is_owned_by(db, r, base_target)]
        if not owned:
            match = "substring"
            rows = db.execute(
                "SELECT id, target, content, source FROM facts"
                " WHERE instr(content, ?) > 0 ORDER BY id",
                (needle,),
            ).fetchall()
            owned = [r for r in rows if self._row_is_owned_by(db, r, base_target)]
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
        i, t, c, s = owned[0]
        report_rows = [
            {"target": self._fact_target(db, i, t), "content": c[:80]}
        ]
        owners_before = self._owners_for_row(db, i, t, c, s)
        table_rows = db.execute(
            "SELECT owner FROM fact_owners WHERE fact_id=?", (i,)
        ).fetchall()
        remaining = owners_before - {base_target}
        if table_rows:
            db.execute(
                "DELETE FROM fact_owners WHERE fact_id=? AND owner=?",
                (i, base_target),
            )
        else:
            # ownerless legacy row: materialize the derived owners that survive
            # (an ambiguous `write`-sourced row keeps its explicit claim)
            for owner in sorted(remaining):
                db.execute(
                    "INSERT OR IGNORE INTO fact_owners(fact_id, owner) VALUES(?,?)",
                    (i, owner),
                )
        if remaining:
            return {
                "status": "removed",
                "needle": needle,
                "match": match,
                "removed": 1,
                "rows": report_rows,
            }
        db.execute("DELETE FROM facts WHERE id=?", (i,))
        db.execute("DELETE FROM fact_owners WHERE fact_id=?", (i,))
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
