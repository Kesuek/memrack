"""base_db.py — built-in "base-db" backend, the stdlib floor of the rack.

SQLite-only store (facts + pointers + FTS5), zero external dependencies:
no vector engine, no network, no wiki requirement. Works solo — one backend
is the whole rack (the degradation law). The schema is intentional as-is;
see docs/schema-base-db.md.
"""

from __future__ import annotations

import errno
import fcntl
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
_SQLITE_CONNECT = sqlite3.connect
_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")
_FACT_ID_TARGET_RE = re.compile(r"^base-db:(\d+)$")
_OWNER_HASH_SUFFIX_RE = re.compile(r"^[0-9a-f]{8}$")
_POINTER_CANONICAL_RE = re.compile(r"^#(\d+)$")
_LEGACY_POINTER_RE = re.compile(r"^(.+)#(\d+)$")
_MAX_SQLITE_INT = 2**63 - 1
_LOCK_NAME = ".memrack.lock"
_REQUIRED_COLUMNS = {
    "facts": (
        "id", "content", "target", "source", "ts", "kind",
        "session_id", "hash", "hits", "meta",
    ),
    "pointers": ("id", "subject", "location", "kind", "ts", "checked"),
}

# DDL statements are executed one by one inside an explicit transaction:
# `executescript()` implicitly commits pending work, which would leave a
# failed schema initialization partially applied.
_SCHEMA_STATEMENTS = (
    """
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
    )
    """,
    "CREATE UNIQUE INDEX IF NOT EXISTS fa_hash ON facts(hash)",
    """
    CREATE TABLE IF NOT EXISTS fact_owners (
      fact_id INTEGER NOT NULL,
      owner   TEXT NOT NULL,
      PRIMARY KEY (fact_id, owner)
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pointers (
      id       INTEGER PRIMARY KEY,
      subject  TEXT NOT NULL,
      location TEXT NOT NULL,
      kind     TEXT,
      ts       TEXT NOT NULL,
      checked  TEXT,
      target   TEXT
    )
    """,
    """
    CREATE TABLE IF NOT EXISTS pointer_aliases (
      alias      TEXT PRIMARY KEY,
      pointer_id INTEGER NOT NULL
    )
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS facts_fts USING fts5(
        content, content='facts', content_rowid='id')
    """,
    """
    CREATE VIRTUAL TABLE IF NOT EXISTS pointers_fts USING fts5(
        subject, location, content='pointers', content_rowid='id')
    """,
    """
    CREATE TABLE IF NOT EXISTS store_meta (
      key   TEXT PRIMARY KEY,
      value TEXT NOT NULL
    )
    """,
)

_POINTER_PREFIX = "pointer:"
_FACT_PREFIX = "base-db:"
_EXPLICIT_OWNER = "write"
_OWNER_MODEL_KEY = "owner_model"
_OWNER_MODEL_VERSION = "2"
_INITIALIZED_KEY = "initialized"
_INITIALIZED_VALUE = "1"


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


def _discard_connection(db, owner) -> None:
    """Make a connection whose ROLLBACK failed unusable.

    A failed ROLLBACK leaves the failed row readable inside the open
    transaction. Closing the connection rolls it back at the C level
    (bypassing the JS authorizer as tested on CPython) and makes every later
    use raise; the owner forgets the connection so no backend method can
    ever read through it again.
    """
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

    COMMIT runs inside the try: a failed COMMIT (authorizer deny, SQLITE_BUSY,
    I/O error) still triggers ROLLBACK, so the connection never stays in an
    open transaction and reads never see a failed row. The original exception
    is preserved. If ROLLBACK itself fails too, the connection is discarded
    (poisoned) so the failed row cannot be read through it.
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
    - generation 1 sent mirrors through the ordinary write path
      (`source='write'`, content-derived `builtin:<src>#<hash8>` target, but
      arbitrary hints were accepted too);
    - generation 2 recorded mirrors as `source='builtin:<src>'`, while
      explicit facts kept `source='write'`.
    It also recorded only the FIRST writer: a later explicit duplicate kept
    the mirror `source` (and the duplicate write never added an owner). Any
    historical row may therefore carry an unrecorded explicit claim.

    Policy: every legacy row keeps the explicit `write` owner, so a mirror
    remove can never delete historical data. A non-`write` source is preserved
    byte-for-byte as an owner (no `.strip()`: `builtin:memory ` is a distinct
    source from `builtin:memory`), and a `write`-sourced row whose target is
    the exact content-derived mirror target also records that mirror claim so
    a mirror remove retracts only its own claim. The row itself stays behind.
    """
    owners = {_EXPLICIT_OWNER}
    if isinstance(source, str) and source and source != _EXPLICIT_OWNER:
        # Exact source identity: whitespace is part of the old writer's key.
        owners.add(source)
        return owners
    mirror = _legacy_mirror_owner(target, content)
    if mirror is not None:
        owners.add(mirror)
    return owners


def _table_columns(db: sqlite3.Connection, table: str) -> list[str] | None:
    rows = db.execute(f"PRAGMA table_info({table})").fetchall()
    if not rows:
        return None
    return [r[1] for r in rows]


def _validate_existing_schema(db: sqlite3.Connection) -> None:
    """Fail before DDL when an existing store has an incomplete table.

    The predecessor probe leaves an invalid `facts` table with only `id,hash`;
    creating the other schema objects first used to mutate that DB permanently
    before the migration's missing-column error. Validate up front instead.
    """
    for table, required in _REQUIRED_COLUMNS.items():
        cols = _table_columns(db, table)
        if cols is None:
            continue
        missing = [c for c in required if c not in cols]
        if missing:
            prefix = "f." if table == "facts" else f"{table}."
            raise sqlite3.OperationalError(f"no such column: {prefix}{missing[0]}")


def _legacy_c0_pointer_target(row_id, location, rows) -> str:
    count = sum(1 for r in rows if r[2] == location)
    if count <= 1:
        return f"{_POINTER_PREFIX}{location}"
    candidate = f"{_POINTER_PREFIX}{location}#{row_id}"
    locations = {r[2] for r in rows}
    while candidate[len(_POINTER_PREFIX):] in locations:
        candidate = f"{candidate}#{row_id}"
    return candidate


def _legacy_c0_pointer_get(rows, target):
    if not target.startswith(_POINTER_PREFIX):
        return None
    rest = target[len(_POINTER_PREFIX):]
    for row_id, _subject, location in rows:
        if location == rest:
            return row_id
    for row_id, _subject, location in rows:
        if _legacy_c0_pointer_target(row_id, location, rows) == target:
            return row_id
    return None


def _legacy_v2_pointer_target(row_id, location, rows) -> str:
    canonical = f"{_POINTER_PREFIX}#{row_id}"
    if (
        isinstance(location, str)
        and location
        and _POINTER_CANONICAL_RE.match(location) is None
        and _LEGACY_POINTER_RE.match(location) is None
    ):
        first = min((r[0] for r in rows if r[2] == location), default=None)
        if first == row_id:
            return f"{_POINTER_PREFIX}{location}"
    return canonical


def _legacy_v2_pointer_get(rows, target):
    if not target.startswith(_POINTER_PREFIX):
        return None
    rest = target[len(_POINTER_PREFIX):]
    by_id = {r[0]: r for r in rows}
    candidates = {}
    canonical = _POINTER_CANONICAL_RE.match(rest)
    if canonical is not None:
        pid = int(canonical.group(1))
        if pid <= _MAX_SQLITE_INT and pid in by_id:
            candidates[pid] = by_id[pid]
    else:
        split = _LEGACY_POINTER_RE.match(rest)
        if split is not None:
            owner_location, pid_text = split.group(1), split.group(2)
            if len(pid_text) <= 19 and int(pid_text) <= _MAX_SQLITE_INT:
                row = by_id.get(int(pid_text))
                if row is not None and row[2] == owner_location:
                    candidates[row[0]] = row
    for row in rows:
        if row[2] == rest:
            candidates[row[0]] = row
    cand = list(candidates.values())
    if not cand:
        return None
    emitters = [
        r for r in cand if _legacy_v2_pointer_target(r[0], r[2], rows) == target
    ]
    if len(emitters) == 1:
        return emitters[0][0]
    if not emitters and len(cand) == 1:
        return cand[0][0]
    return None


def _legacy_pointer_alias_map(rows) -> dict[str, int]:
    """All historical pointer targets -> row id, conflicts marked -1.

    Both predecessor alias schemes are considered because a store may have
    been created by the old c0d518 writer or by the later canonical-#id writer.
    A target that maps to two different rows under the two schemes is
    irrecoverably ambiguous and maps to -1 (fail closed).
    """
    if not rows:
        return {}
    aliases = set()
    for row_id, _subject, location in rows:
        aliases.add(f"{_POINTER_PREFIX}{location}")
        aliases.add(_legacy_c0_pointer_target(row_id, location, rows))
        aliases.add(_legacy_v2_pointer_target(row_id, location, rows))
    result: dict[str, int] = {}
    for alias in aliases:
        winners = set()
        for winner in (
            _legacy_c0_pointer_get(rows, alias),
            _legacy_v2_pointer_get(rows, alias),
        ):
            if winner is not None:
                winners.add(winner)
        if len(winners) > 1:
            result[alias] = -1
        elif winners:
            result[alias] = next(iter(winners))
    return result


def _pointer_target_available(db, row_id: int, target: str) -> bool:
    if not target.startswith(_POINTER_PREFIX) or len(target) <= len(_POINTER_PREFIX):
        return False
    if (
        db.execute(
            "SELECT 1 FROM pointers WHERE target=? AND id<>? LIMIT 1",
            (target, row_id),
        ).fetchone()
        is not None
    ):
        return False
    aliases = db.execute(
        "SELECT pointer_id FROM pointer_aliases WHERE alias=?", (target,)
    ).fetchall()
    for (pid,) in aliases:
        if pid < 0 or pid != row_id:
            return False
    rest = target[len(_POINTER_PREFIX):]
    if (
        db.execute(
            "SELECT 1 FROM pointers WHERE location=? AND id<>? LIMIT 1",
            (rest, row_id),
        ).fetchone()
        is not None
    ):
        return False
    canonical = _POINTER_CANONICAL_RE.match(rest)
    if canonical is not None:
        pid = int(canonical.group(1))
        if pid > _MAX_SQLITE_INT or pid != row_id:
            return False
    split = _LEGACY_POINTER_RE.match(rest)
    if split is not None:
        owner_location, pid_text = split.group(1), split.group(2)
        if len(pid_text) <= 19 and int(pid_text) <= _MAX_SQLITE_INT:
            other_id = int(pid_text)
            if other_id != row_id and db.execute(
                "SELECT 1 FROM pointers WHERE id=? AND location=? LIMIT 1",
                (other_id, owner_location),
            ).fetchone() is not None:
                return False
    return True


def _allocate_pointer_target(db, row_id: int, location: str, preferred=None) -> str:
    candidates = []
    if preferred:
        candidates.append(preferred)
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
        if first is not None and first[0] == row_id:
            candidates.append(f"{_POINTER_PREFIX}{location}")
    base = f"{_POINTER_PREFIX}#{row_id}"
    candidates.append(base)
    suffix = 1
    while True:
        for candidate in candidates:
            if _pointer_target_available(db, row_id, candidate):
                return candidate
        candidates = [f"{base}~{suffix}"]
        suffix += 1


def _snapshot_regular_fds() -> dict[int, tuple[tuple[int, int], str | None]]:
    snapshot: dict[int, tuple[tuple[int, int], str | None]] = {}
    try:
        names = os.listdir("/proc/self/fd")
    except OSError as exc:
        raise PathLawError(f"cannot inspect process file descriptors: {exc}") from exc
    for name in names:
        try:
            fd = int(name)
            st = os.fstat(fd)
        except (ValueError, OSError):
            continue
        if stat.S_ISREG(st.st_mode):
            try:
                target = os.readlink(f"/proc/self/fd/{fd}")
            except OSError:
                target = None
            snapshot[fd] = ((st.st_dev, st.st_ino), target)
    return snapshot


def _entry_regular_inode(
    store_fd: int, name: str, *, reject_non_regular: bool = False
) -> tuple[int, int] | None:
    try:
        st = os.stat(name, dir_fd=store_fd, follow_symlinks=False)
    except FileNotFoundError:
        return None
    except OSError:
        return None
    if not stat.S_ISREG(st.st_mode):
        if reject_non_regular:
            raise PathEscapeError(
                f"symlinked or non-regular store entry not allowed: {name}"
            )
        return None
    return (st.st_dev, st.st_ino)


def _verify_sqlite_fds(
    pinned: tuple[int, int],
    store_fd: int,
    db_name: str,
    conn: sqlite3.Connection,
) -> None:
    """Prove SQLite opened the pinned DB inode (and only in-store sidecars).

    Attribution is path-based per descriptor (readlink of each open regular
    fd) against the canonical main database path SQLite reports; unrelated
    fds opened concurrently by other threads are not attributed to SQLite,
    and concurrent descriptor-number reuse cannot hide SQLite's own fds.
    A final DB-component symlink swap (even one swapped back before this
    check) makes SQLite resolve a different canonical path/inode and fails.
    """
    try:
        rows = conn.execute("PRAGMA database_list").fetchall()
    except sqlite3.Error as exc:
        raise PathLawError(f"cannot inspect sqlite database paths: {exc}") from exc
    main_path = next((r[2] for r in rows if r[1] == "main"), None)
    if not isinstance(main_path, str) or not main_path.startswith("/"):
        raise PathEscapeError(
            "sqlite connection did not open the pinned database file"
        )
    try:
        main_st = os.stat(main_path)
    except OSError as exc:
        raise PathEscapeError(
            "sqlite connection database path is not inspectable"
        ) from exc
    if (main_st.st_dev, main_st.st_ino) != pinned:
        raise PathEscapeError(
            "sqlite connection did not open the pinned database file"
        )
    allowed = {pinned}
    lock_inode = _entry_regular_inode(store_fd, _LOCK_NAME)
    if lock_inode is not None:
        allowed.add(lock_inode)
    for suffix in ("-wal", "-shm", "-journal"):
        inode = _entry_regular_inode(
            store_fd, db_name + suffix, reject_non_regular=True
        )
        if inode is not None:
            allowed.add(inode)
    sqlite_paths = {main_path}
    for suffix in ("-wal", "-shm", "-journal"):
        sqlite_paths.add(main_path + suffix)
    after = _snapshot_regular_fds()
    sqlite_fds = [
        entry for entry in after.values() if entry[1] in sqlite_paths
    ]
    for inode, _target in sqlite_fds:
        if inode not in allowed:
            raise PathEscapeError(
                "sqlite connection opened a file outside the pinned store"
            )
    # The main descriptor must be open and point at the pinned inode.
    if not any(
        inode == pinned and target == main_path for inode, target in sqlite_fds
    ):
        raise PathEscapeError(
            "sqlite connection did not open the pinned database file"
        )


def _db_has_durable_state(store_fd: int, db_name: str) -> bool:
    """True if the database was initialized/completed or holds any rows.

    Cleanup of a failed fresh initializer must never unlink a peer's durable
    store. Any inspection failure is treated as durable (fail closed).
    """
    try:
        probe = _SQLITE_CONNECT(
            f"file:/proc/self/fd/{store_fd}/{db_name}?mode=ro",
            uri=True,
            timeout=2.0,
            isolation_level=None,
        )
    except sqlite3.Error:
        return True
    try:
        tables = {
            r[0]
            for r in probe.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
            ).fetchall()
        }
        if "store_meta" in tables:
            row = probe.execute(
                "SELECT value FROM store_meta WHERE key=?",
                (_INITIALIZED_KEY,),
            ).fetchone()
            if row is not None and row[0] == _INITIALIZED_VALUE:
                return True
        for table in ("facts", "pointers"):
            if table in tables and probe.execute(
                f"SELECT 1 FROM {table} LIMIT 1"
            ).fetchone() is not None:
                return True
        return False
    except sqlite3.Error:
        return True
    finally:
        try:
            probe.close()
        except sqlite3.Error:
            pass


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
        self._lock_fd: int | None = None
        self._poisoned = False

    # ── lifecycle ──

    @staticmethod
    def _open_lock_fd(store_fd: int) -> int:
        try:
            return os.open(
                _LOCK_NAME,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=store_fd,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PathEscapeError(
                    f"symlinked scope path component not allowed: {_LOCK_NAME}"
                ) from exc
            raise PathLawError(f"cannot open store lock {_LOCK_NAME}: {exc}") from exc

    @classmethod
    def _release_lock(cls, lock_fd: int | None) -> None:
        if lock_fd is None or lock_fd < 0:
            return
        try:
            os.close(lock_fd)
        except OSError:
            pass

    @classmethod
    def _cleanup_created_entries(
        cls, store_fd: int, lock_fd: int, db_name: str
    ) -> None:
        """Remove a fresh DB only if this initializer exclusively owns names.

        Every live backend holds a shared flock on the store lock for its
        lifetime; an initializer in the connect/schema/migration window holds
        one too. Cleanup requires an exclusive non-blocking lock after
        releasing our own shared lock AND proves the database has no durable
        state (no successful-initialize marker, no committed facts/pointers):
        a live, in-flight, or already-shut-down peer's store is never
        unlinked. Any inspection error skips cleanup (fail closed).
        """
        cls._release_lock(lock_fd)
        try:
            guard_fd = cls._open_lock_fd(store_fd)
        except PathLawError:
            return
        try:
            try:
                fcntl.flock(guard_fd, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                _LOG.info(
                    "base-db cleanup skipped: another instance holds the store"
                )
                return
            if cls._entry_exists(store_fd, db_name) and _db_has_durable_state(
                store_fd, db_name
            ):
                _LOG.info(
                    "base-db cleanup skipped: database holds durable peer state"
                )
                return
            for suffix in ("", "-wal", "-shm", "-journal"):
                try:
                    os.unlink(db_name + suffix, dir_fd=store_fd)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    _LOG.warning(
                        "base-db cleanup failed for %s%s: %s",
                        db_name,
                        suffix,
                        exc,
                    )
        finally:
            os.close(guard_fd)

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        home = Path(hermes_home) if hermes_home else default_hermes_home()
        paths = scope_paths(home)
        with self._lock:
            assert_scope_contained(paths)
            store_fd = open_scope_dirs(paths)
            lock_fd = -1
            keep_lock = False
            try:
                lock_fd = self._open_lock_fd(store_fd)
                # Shared: concurrent initializers may proceed, while cleanup of
                # a fresh DB requires exclusive ownership of the names.
                fcntl.flock(lock_fd, fcntl.LOCK_SH)
                assert_store_fd_current(store_fd, paths)
                db_path = paths.memrack_db
                db_name = db_path.name
                existed = self._entry_exists(store_fd, db_name)
                db_created = False
                if existed:
                    try:
                        db_fd = os.open(
                            db_name,
                            os.O_RDWR | os.O_NOFOLLOW,
                            dir_fd=store_fd,
                        )
                    except OSError as exc:
                        raise self._entry_open_error(db_name, exc) from exc
                else:
                    try:
                        db_fd = os.open(
                            db_name,
                            os.O_RDWR | os.O_CREAT | os.O_EXCL | os.O_NOFOLLOW,
                            0o600,
                            dir_fd=store_fd,
                        )
                        db_created = True
                    except FileExistsError:
                        try:
                            db_fd = os.open(
                                db_name,
                                os.O_RDWR | os.O_NOFOLLOW,
                                dir_fd=store_fd,
                            )
                        except OSError as exc:
                            raise self._entry_open_error(db_name, exc) from exc
                    except OSError as exc:
                        raise self._entry_open_error(db_name, exc) from exc
                try:
                    pinned_st = os.fstat(db_fd)
                    if not stat.S_ISREG(pinned_st.st_mode):
                        raise PathLawError(
                            f"database entry is not a regular file: {db_name}"
                        )
                    pinned_inode = (pinned_st.st_dev, pinned_st.st_ino)
                finally:
                    os.close(db_fd)
                try:
                    conn = sqlite3.connect(
                        f"file:/proc/self/fd/{store_fd}/{db_name}?mode=rw",
                        uri=True,
                        check_same_thread=False,
                        timeout=5.0,
                        isolation_level=None,
                    )
                except BaseException as exc:
                    try:
                        assert_store_fd_current(store_fd, paths)
                    except PathLawError as escape:
                        if db_created:
                            self._cleanup_created_entries(
                                store_fd, lock_fd, db_name
                            )
                            lock_fd = -1
                        raise escape from exc
                    if db_created:
                        self._cleanup_created_entries(store_fd, lock_fd, db_name)
                        lock_fd = -1
                    raise
                try:
                    assert_store_fd_current(store_fd, paths)
                    _verify_sqlite_fds(pinned_inode, store_fd, db_name, conn)
                    _validate_existing_schema(conn)
                    with _transaction(conn):
                        for statement in _SCHEMA_STATEMENTS:
                            conn.execute(statement)
                        pointer_cols = _table_columns(conn, "pointers") or []
                        if "target" in pointer_cols:
                            conn.execute(
                                "CREATE UNIQUE INDEX IF NOT EXISTS"
                                " pointers_target ON pointers(target)"
                                " WHERE target IS NOT NULL"
                            )
                        assert_store_fd_current(store_fd, paths)
                    # Migrations stay patchable top-level calls; each is
                    # transactional and never nests inside the DDL txn.
                    self._migrate_fact_owners(conn)
                    self._migrate_pointer_targets(conn)
                    conn.execute("PRAGMA journal_mode=WAL")
                    conn.execute("PRAGMA busy_timeout=3000")
                    # Open WAL/SHM fds while the pinned store path is still
                    # valid; an empty transaction forces SQLite to open them so
                    # a later ancestor rename cannot redirect sidecar lookup.
                    with _transaction(conn):
                        pass
                    self._enforce_db_mode(store_fd, db_name)
                    assert_store_fd_current(store_fd, paths)
                    _verify_sqlite_fds(pinned_inode, store_fd, db_name, conn)
                    # Durable proof that this initialization completed: a
                    # failed concurrent initializer's cleanup checks this and
                    # preserves the committed store even after this peer closed.
                    with _transaction(conn, owner=self):
                        conn.execute(
                            "INSERT OR REPLACE INTO store_meta(key, value)"
                            " VALUES(?,?)",
                            (_INITIALIZED_KEY, _INITIALIZED_VALUE),
                        )
                except BaseException:
                    try:
                        conn.close()
                    except sqlite3.Error:
                        pass
                    if db_created:
                        self._cleanup_created_entries(store_fd, lock_fd, db_name)
                        lock_fd = -1
                    raise
                old = self._db
                old_lock = self._lock_fd
                self._db = conn
                self._path = db_path
                self._lock_fd = lock_fd
                self._poisoned = False
                keep_lock = True
                if old is not None:
                    try:
                        old.close()
                    except sqlite3.Error:
                        _LOG.warning("base-db old connection close failed")
                self._release_lock(old_lock)
            finally:
                if not keep_lock and lock_fd >= 0:
                    self._release_lock(lock_fd)
                os.close(store_fd)

    @staticmethod
    def _entry_open_error(name: str, exc: OSError) -> PathLawError:
        if exc.errno in (errno.ELOOP, errno.EISDIR, errno.ENOTDIR):
            return PathEscapeError(
                f"symlinked or non-regular database entry not allowed: {name}"
            )
        return PathLawError(f"cannot open database entry {name}: {exc}")

    @staticmethod
    def _entry_exists(store_fd: int, name: str) -> bool:
        try:
            os.stat(name, dir_fd=store_fd, follow_symlinks=False)
        except FileNotFoundError:
            return False
        except OSError as exc:
            raise PathLawError(f"cannot stat scope entry {name!r}: {exc}") from exc
        return True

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
        """Backfill/reconcile per-row owners for stores written before the
        current owner model existed.

        Legacy ownership is irrecoverable in full (see `_legacy_owners`):
        every legacy row keeps `write` because the old schema recorded only
        the first writer; a non-`write` source keeps its exact identity; a
        `write`-sourced row with a content-derived mirror target also keeps
        the mirror claim. A mirror remove retracts only the mirror claim and
        never deletes historical data.

        Intermediate stores (e.g. upgraded by 7afd169110) may already carry
        owner rows backfilled by that earlier migration: those dropped the
        `write` claim for non-`write` sources and stripped whitespace from
        source identities. Stores without the current owner-model stamp are
        reconciled conservatively: every owner claim is preserved, the
        explicit `write` claim is restored, and a whitespace source that was
        provably normalized to its stripped form is restored byte-for-byte
        (the wrong normalized owner is removed). Rows gaining the stamp are
        thereafter exact; ownerless rows are always backfilled on open.
        Idempotent.
        """
        with _transaction(db):
            row = db.execute(
                "SELECT value FROM store_meta WHERE key=?", (_OWNER_MODEL_KEY,)
            ).fetchone()
            stamped = row is not None and row[0] == _OWNER_MODEL_VERSION
            facts = db.execute(
                "SELECT f.id, f.content, f.target, f.source FROM facts f"
            ).fetchall()
            for fact_id, content, target, source in facts:
                existing = {
                    r[0]
                    for r in db.execute(
                        "SELECT owner FROM fact_owners WHERE fact_id=?",
                        (fact_id,),
                    ).fetchall()
                }
                derived = _legacy_owners(target, content, source)
                if not existing:
                    desired = derived
                elif stamped:
                    continue
                elif (
                    isinstance(source, str)
                    and source != source.strip()
                    and existing == {source.strip()}
                ):
                    # Intermediate migration normalized the source; restore the
                    # exact identity and never keep the wrong stripped owner.
                    desired = derived
                    for owner in existing - desired:
                        db.execute(
                            "DELETE FROM fact_owners WHERE fact_id=? AND owner=?",
                            (fact_id, owner),
                        )
                else:
                    # Pre-stamp owner rows may be incomplete (missing `write`
                    # or a mirror claim): add conservative claims, remove none.
                    desired = existing | derived
                for owner in sorted(desired - existing):
                    db.execute(
                        "INSERT OR IGNORE INTO fact_owners(fact_id, owner)"
                        " VALUES(?,?)",
                        (fact_id, owner),
                    )
            db.execute(
                "INSERT OR REPLACE INTO store_meta(key, value) VALUES(?,?)",
                (_OWNER_MODEL_KEY, _OWNER_MODEL_VERSION),
            )

    def _migrate_pointer_targets(self, db: sqlite3.Connection) -> None:
        """Materialize collision-safe pointer targets and legacy aliases.

        Stores written before `pointers.target` existed get the column, a
        legacy alias map (ambiguous aliases marked -1) and a stored target per
        row. New canonical targets avoid every existing target/location/alias
        of another row, so a delivered target round-trips even after later
        inserts and reopen. Idempotent.
        """
        cols = _table_columns(db, "pointers") or []
        with _transaction(db):
            if "target" not in cols:
                rows = db.execute(
                    "SELECT id, subject, location FROM pointers ORDER BY id"
                ).fetchall()
                db.execute("ALTER TABLE pointers ADD COLUMN target TEXT")
                for alias, pointer_id in sorted(
                    _legacy_pointer_alias_map(rows).items()
                ):
                    db.execute(
                        "INSERT OR REPLACE INTO pointer_aliases(alias, pointer_id)"
                        " VALUES(?,?)",
                        (alias, pointer_id),
                    )
                for row_id, _subject, location in rows:
                    preferred = _legacy_c0_pointer_target(row_id, location, rows)
                    target = _allocate_pointer_target(
                        db, row_id, location, preferred=preferred
                    )
                    db.execute(
                        "UPDATE pointers SET target=? WHERE id=?",
                        (target, row_id),
                    )
            else:
                missing = db.execute(
                    "SELECT id, location FROM pointers WHERE target IS NULL"
                    " ORDER BY id"
                ).fetchall()
                for row_id, location in missing:
                    target = _allocate_pointer_target(db, row_id, location)
                    db.execute(
                        "UPDATE pointers SET target=? WHERE id=?",
                        (target, row_id),
                    )
            db.execute(
                "CREATE UNIQUE INDEX IF NOT EXISTS pointers_target"
                " ON pointers(target) WHERE target IS NOT NULL"
            )

    def shutdown(self) -> None:
        with self._lock:
            if self._db is not None:
                try:
                    self._db.close()
                except sqlite3.Error:
                    _LOG.warning("base-db connection close failed")
                finally:
                    self._db = None
            self._release_lock(self._lock_fd)
            self._lock_fd = None
            self._poisoned = False

    @property
    def db_path(self) -> Path | None:
        return self._path

    def _connection(self) -> sqlite3.Connection:
        if self._db is None:
            if self._poisoned:
                raise RuntimeError(
                    "base-db connection was discarded after a failed rollback;"
                    " initialize() again"
                )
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
        """Return the stored, collision-safe pointer target for this row."""
        row = db.execute(
            "SELECT target FROM pointers WHERE id=?", (pointer_id,)
        ).fetchone()
        if row is not None and isinstance(row[0], str) and row[0]:
            return row[0]
        return f"{_POINTER_PREFIX}#{pointer_id}"

    # ── write ──

    def write(self, kind, content, *, tags=None, target_hint=None, session_id="") -> dict:
        kind, text = _validate_write(kind, content)
        tag_list = _validate_tags(tags)
        hint = _validate_target_hint(target_hint)
        session = _validate_session_id(session_id)
        with self._lock:
            db = self._connection()
            with _transaction(db, owner=self):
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
            with _transaction(db, owner=self):
                cur = db.execute(
                    "INSERT INTO pointers(subject, location, kind, ts, checked)"
                    " VALUES(?,?,?,?,'')",
                    (subject, location, kind, now),
                )
                row_id = cur.lastrowid
                target = _allocate_pointer_target(db, row_id, location)
                db.execute(
                    "UPDATE pointers SET target=? WHERE id=?", (target, row_id)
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
        stored = db.execute(
            "SELECT id, subject, location, ts FROM pointers WHERE target=?",
            (target,),
        ).fetchall()
        aliases = [
            row[0]
            for row in db.execute(
                "SELECT pointer_id FROM pointer_aliases WHERE alias=?", (target,)
            ).fetchall()
        ]
        if len(stored) > 1:
            _LOG.warning(
                "base-db pointer target %r is stored more than once — refusing",
                target,
            )
            return None
        if stored:
            row = stored[0]
            if any(pid < 0 or pid != row[0] for pid in aliases):
                _LOG.warning(
                    "base-db pointer target %r conflicts with a legacy alias"
                    " — refusing to guess",
                    target,
                )
                return None
        elif aliases:
            distinct = set(aliases)
            if len(distinct) != 1 or next(iter(distinct)) < 0:
                _LOG.warning(
                    "base-db pointer target %r is ambiguous across legacy"
                    " aliases — refusing to guess",
                    target,
                )
                return None
            pid = next(iter(distinct))
            row = db.execute(
                "SELECT id, subject, location, ts FROM pointers WHERE id=?",
                (pid,),
            ).fetchone()
            if row is None:
                return None
        else:
            candidates = self._pointer_candidates(db, rest)
            if not candidates:
                return None
            # A target that exactly one row emits today always resolves to that
            # row: the round-trip law is unconditional.
            emitters = [
                cand
                for cand in candidates
                if self._pointer_target(db, cand[0], cand[2]) == target
            ]
            if len(emitters) == 1:
                row = emitters[0]
            elif not emitters and len(candidates) == 1:
                row = candidates[0]
            else:
                _LOG.warning(
                    "base-db pointer target %r is ambiguous across aliases"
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
            with _transaction(db, owner=self):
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
                with _transaction(db, owner=self):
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
            with _transaction(db, owner=self):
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


def export_backend() -> BaseDbBackend:
    """Registry entry point: one base-db built-in instance."""
    return BaseDbBackend()
