"""ingest.py — the persistent ingest queue and its batch-checkpointing worker.

This is the generalized async-ingest slice: one `ingest_jobs` table in the
backend's own SQLite store, a claim gate that re-checks the row state inside
the UPDATE, a worker that embeds a queued source batch-wise with a per-batch
checkpoint (`idx_meta` key `src_progress:<source_ref>`), crash resume at the
committed batch boundary, the three-attempts-then-terminal-failed rule, and a
retention sweep for old terminal rows.

Queue states: `queued` | `running` | `done` | `failed`. The table DDL is the
frozen legacy shape (columns identical to the old vec store: `id`,
`source_ref UNIQUE`, `path`, `text`, `chunk_chars`, `chunk_overlap`, `state`,
`chunks_done`, `chunks_total`, `error`, `created_at`, `updated_at`).

The queue never copies backend knowledge — it drives the backend through a
small PUBLIC coupling surface (no private attributes, no chunk logic):

- `queue_store() -> sqlite3.Connection | None` — the store carrying
  `ingest_jobs` and the `idx_meta(key, value)` marker table (None before
  initialize).
- `store_lock()` — the backend's store lock; the queue holds it for short
  SQL sections only, never across an embedding call.
- `ingest_ready() -> bool` — the claim gate (a backend without a ready
  embedder burns no attempts: jobs wait honestly queued).
- `embed_batch_size() -> int` and `embed_batch(texts) -> list[list[float]]`.
- `prepare_chunks(text, *, chunk_chars, chunk_overlap, path, source_ref)` —
  chunking plus any per-chunk source context prefix.
- `read_source(path, pages=None) -> str` — fallback re-read when a queued row
  lost its text snapshot.
- `write_source_batch(conn, source_ref, chunks, vectors, start) -> int` —
  insert one embedded batch for `[start:]`; replaces the source's old chunks
  at `start == 0`. An EMPTY batch at `start == 0` is the discard call (used
  when a checkpoint is rejected): it clears the source's partial rows without
  writing new ones. The caller owns the transaction.
- `finalize_source(conn, source_ref, text)` — completion bookkeeping (dedupe
  marker, orphan cleanup). The caller owns the transaction.

Re-ingest rules (same `source_ref`): a `queued`/`done`/`failed` row is
REPLACED by a fresh `queued` row (new job id, stale checkpoint dropped); a
`running` row is never orphaned — the enqueue answers
`{"status": "running", "job_id": <live job>}` and retries after completion.

Config switch: `ingest_async_enabled(config)` reads `vec_ingest_async`
(default False; bool or `true/yes/on/1` strings). Off = the caller stays fully
synchronous and never touches the queue.

`IngestQueue(backend, *, retry_delay=2.0, claim_fn=None, auto_start=True)`:
`claim_fn` is the injectable claim seam (a callable returning a job dict or
None) — tests park the claim gate by assigning `claim_fn`, never by patching
private attributes; `auto_start` controls whether `enqueue` wakes the worker.

Resume contract (chunk identity): the checkpoint (`idx_meta` key
`src_progress:<source_ref>`) stores `{done, total, job, fingerprint}` where
`fingerprint = manifest_fingerprint(chunks)` hashes every prepared chunk by
index (`[(index, chunk_sha256), ...]`). Resume is taken ONLY when job id,
`total` AND fingerprint all match the freshly prepared chunks; any other
checkpoint (foreign job, stale total, missing/foreign fingerprint) is dropped
together with the source's partial rows (an empty batch-0 `write_source_batch`
call = the Replacement-Law) and the source restarts from chunk 0. No legacy
migration: a checkpoint without a fingerprint is discarded by construction.

Stuck law (one truth): `running_job_is_stuck(updated_at, worker_live=...)` is
the only decision whether a `running` row is abandoned:
`worker_live is False` -> stuck at any age (startup recovery: no worker left
to finish it); `worker_live is True` -> stuck only when the row is older than
`STALE_RUNNING_S` (an unparseable timestamp is never stale). `requeue_stuck_running`
and the enqueue gate both call this one function; enqueue conservatively
assumes `worker_live=True` (another process may own the row) so only an
age-stale `running` row is replaced by a fresh `queued` one.
`run_worker()` counts as a live worker while it loops (not just the background
thread): a direct `run_worker()` cycle sweep must never requeue a fresh row
held by another worker. Claiming stays atomic — the UPDATE re-checks
`state='queued'` so two workers racing for the same row leave exactly one
winner; the UNIQUE `source_ref` keeps one job per source.

Known limit (documented, not built): chunk id allocation uses `MAX(id)+1` in
the vec store and is only safe inside one process holding the store lock —
two processes writing the same store can collide and `INSERT OR REPLACE`
silently overwrites a foreign chunk row.
"""

from __future__ import annotations

import calendar
import hashlib
import json
import sqlite3
import threading
import time
from collections.abc import Mapping
from typing import Any

from memrack_core.kernel.contracts import utc_now_iso
from memrack_core.kernel.log import get_logger

__all__ = [
    "DEFAULT_RETENTION_S",
    "INGEST_JOBS_DDL",
    "MAX_ATTEMPTS",
    "STALE_RUNNING_S",
    "SYNC_CHUNK_LIMIT",
    "IngestQueue",
    "ensure_schema",
    "ingest_async_enabled",
    "ingest_status",
    "job_age_seconds",
    "manifest_fingerprint",
    "running_job_is_stuck",
]

_LOG = get_logger("ltm.ingest")

SYNC_CHUNK_LIMIT = 64  # chunks_est <= 64 stays synchronous (also flag on)
STALE_RUNNING_S = 15 * 60  # a 'running' row untouched this long is abandoned
MAX_ATTEMPTS = 3  # attempts, then terminal failed
DEFAULT_RETENTION_S = 7 * 86400  # terminal job rows older than this are swept

INGEST_JOBS_DDL = (
    "CREATE TABLE IF NOT EXISTS ingest_jobs ("
    "  id INTEGER PRIMARY KEY,"
    "  source_ref TEXT NOT NULL UNIQUE,"
    "  path TEXT,"
    "  text TEXT,"
    "  chunk_chars INTEGER, chunk_overlap INTEGER,"
    "  state TEXT NOT NULL CHECK (state IN"
    "    ('queued','running','done','failed')),"
    "  chunks_done INTEGER DEFAULT 0, chunks_total INTEGER DEFAULT 0,"
    "  error TEXT, created_at TEXT, updated_at TEXT);"
)

_PROGRESS_PREFIX = "src_progress:"
_TERMINAL_STATES = ("done", "failed")
_TRUTHY_STRINGS = ("true", "yes", "on", "1")


def ensure_schema(conn: sqlite3.Connection) -> None:
    """Create the frozen `ingest_jobs` table (idempotent)."""
    conn.executescript(INGEST_JOBS_DDL)
    conn.commit()


def ingest_async_enabled(config: Any) -> bool:
    """Read the `vec_ingest_async` switch (default False; mapping or config object)."""
    if isinstance(config, Mapping):
        raw = config.get("vec_ingest_async")
    else:
        raw = getattr(config, "vec_ingest_async", None)
    if isinstance(raw, bool):
        return raw
    return str(raw or "").strip().lower() in _TRUTHY_STRINGS


def job_age_seconds(ts: Any) -> float | None:
    """Seconds since one of our UTC-Z stamps (None when unparseable).

    Accepts the kernel dotted form (`...%fZ`) and the legacy glued micros
    (`...%06dZ`, no dot). A foreign-format row is never called stale.
    """
    text = str(ts or "").strip()
    if not text.endswith("Z"):
        return None
    text = text[:-1]
    if len(text) > 19 and text[-6:].isdigit() and text[19] != ".":
        text = text[:19] + "." + text[-6:]
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return max(0.0, time.time() - calendar.timegm(time.strptime(text, fmt)))
        except ValueError:
            continue
    return None


def running_job_is_stuck(updated_at: Any, *, worker_live: bool) -> bool:
    """The ONE rule: is a 'running' ingest row abandoned?

    Order: a dead worker makes every running row stuck at any age (nobody is
    left to finish it). With a live worker only rows untouched for more than
    STALE_RUNNING_S seconds are stuck — a live job refreshes `updated_at` per
    batch and is never stomped. A foreign/unparseable timestamp is never
    called stale while the worker is live.
    """
    if not worker_live:
        return True
    age = job_age_seconds(updated_at)
    return age is not None and age > STALE_RUNNING_S


def manifest_fingerprint(chunks: Any) -> str:
    """Deterministic sha256 over the chunk manifest `[(index, chunk_sha256), ...]`.

    A checkpoint resumes only when this fingerprint still matches the freshly
    prepared chunks: a changed source with the same chunk count invalidates
    the old boundary.
    """
    manifest = [
        [index, hashlib.sha256(str(chunk).encode("utf-8", "replace")).hexdigest()]
        for index, chunk in enumerate(chunks)
    ]
    payload = json.dumps(manifest, separators=(",", ":"), ensure_ascii=True)
    return hashlib.sha256(payload.encode("ascii")).hexdigest()


def _job_wire(row: Any) -> dict[str, Any]:
    (
        jid,
        ref,
        state,
        done,
        total,
        error,
        path,
        chunk_chars,
        chunk_overlap,
        created_at,
        updated_at,
    ) = row
    done = int(done or 0)
    total = int(total or 0)
    return {
        "id": int(jid),
        "source_ref": ref,
        "state": state,
        "chunks_done": done,
        "chunks_total": total,
        "error": error,
        "path": path,
        "chunk_chars": chunk_chars,
        "chunk_overlap": chunk_overlap,
        "created_at": created_at,
        "updated_at": updated_at,
        "progress": (done / total) if total else 0.0,
    }


class IngestQueue:
    """Persistent ingest queue + worker bound to one backend instance."""

    def __init__(
        self,
        backend: Any,
        *,
        retry_delay: float = 2.0,
        claim_fn: Any = None,
        auto_start: bool = True,
    ) -> None:
        if backend is None:
            raise ValueError("backend required")
        self.backend = backend
        self.retry_delay = max(0.0, float(retry_delay))
        self.claim_fn = claim_fn
        self.auto_start = bool(auto_start)
        self._attempts: dict[int, int] = {}
        self._worker: threading.Thread | None = None
        self._active_runs = 0
        self._runs_lock = threading.Lock()
        self._worker_stop = threading.Event()
        self._worker_start_lock = threading.Lock()

    # ── store seams ──

    def _now(self) -> str:
        return utc_now_iso()

    def _store(self) -> sqlite3.Connection:
        conn = self.backend.queue_store()
        if conn is None:
            raise RuntimeError(
                "ingest store is not available (backend not initialized or shut down)"
            )
        return conn

    @staticmethod
    def _validate_ref(source_ref: Any) -> str:
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError(
                "source_ref required (a stable reading reference, "
                "e.g. a wiki path or a file path)"
            )
        return source_ref.strip()

    # ── queue operations ──

    def counts(self) -> dict[str, int]:
        """Nonzero job counts by state ({queued|running|failed: n}); {} when idle."""
        conn = self.backend.queue_store()
        if conn is None:
            return {}
        try:
            with self.backend.store_lock():
                rows = conn.execute(
                    "SELECT state, COUNT(*) FROM ingest_jobs"
                    " WHERE state IN ('queued','running','failed')"
                    " GROUP BY state"
                ).fetchall()
        except sqlite3.DatabaseError:
            return {}
        return {state: int(n) for state, n in rows if int(n)}

    def enqueue(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int = 1200,
        chunk_overlap: int = 0,
        chunks_est: int | None = None,
    ) -> dict[str, Any]:
        """Take one ingest job and answer at once (or `running` for a live job)."""
        ref = self._validate_ref(source_ref)
        if text is None and path is None:
            raise ValueError("text or path required (the source snapshot or its path)")
        if text is not None and not isinstance(text, str):
            raise ValueError(f"invalid text {text!r} (expected str)")
        try:
            est = int(chunks_est if chunks_est is not None else 0)
            chars = int(chunk_chars if chunk_chars is not None else 1200)
            overlap = int(chunk_overlap if chunk_overlap is not None else 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                "invalid enqueue numbers chunks_est=%r chunk_chars=%r chunk_overlap=%r"
                % (chunks_est, chunk_chars, chunk_overlap)
            ) from exc
        if est < 0:
            raise ValueError(f"invalid chunks_est {chunks_est!r} (expected >= 0)")
        conn = self._store()
        now = self._now()
        with self.backend.store_lock():
            prior = conn.execute(
                "SELECT id, state, COALESCE(chunks_done, 0), COALESCE(chunks_total, 0),"
                " updated_at FROM ingest_jobs WHERE source_ref = ?",
                (ref,),
            ).fetchone()
            if prior is not None and prior[1] == "running":
                # Enqueue cannot see another process's worker: assume the row is
                # live until its age passes STALE_RUNNING_S (the staleness
                # branch of the one stuck law), else it stays 'running' forever.
                if not running_job_is_stuck(prior[4], worker_live=True):
                    # A live worker holds this row: replacing it would orphan
                    # its later UPDATEs. The caller gets "running" and retries.
                    queue_len = conn.execute(
                        "SELECT COUNT(*) FROM ingest_jobs WHERE state = 'queued'"
                    ).fetchone()[0]
                    return {
                        "status": "running",
                        "source_ref": ref,
                        "job_id": int(prior[0]),
                        "chunks_total": int(prior[3]),
                        "chunks_done": int(prior[2]),
                        "queue_len": int(queue_len),
                    }
            conn.execute(
                "INSERT OR REPLACE INTO ingest_jobs(source_ref, path, text,"
                " chunk_chars, chunk_overlap, state, chunks_done, chunks_total,"
                " error, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?, 'queued', 0, ?, NULL, ?, ?)",
                (
                    ref,
                    str(path) if path is not None else None,
                    text,
                    chars,
                    overlap,
                    est,
                    now,
                    now,
                ),
            )
            conn.execute(
                "DELETE FROM idx_meta WHERE key = ?", (_PROGRESS_PREFIX + ref,)
            )
            job_id = conn.execute(
                "SELECT id FROM ingest_jobs WHERE source_ref = ?", (ref,)
            ).fetchone()[0]
            queue_len = conn.execute(
                "SELECT COUNT(*) FROM ingest_jobs WHERE state = 'queued'"
            ).fetchone()[0]
            conn.commit()
        if self.auto_start:
            self.start_worker()
        _LOG.info(
            "ingest: job %s queued for %r (%s chunks est., queue %s)",
            job_id,
            ref,
            est,
            queue_len,
        )
        return {
            "status": "queued",
            "source_ref": ref,
            "job_id": int(job_id),
            "chunks_est": est,
            "chunks_total": est,
            "chunks_done": 0,
            "queue_len": int(queue_len),
        }

    def claim_next(self) -> dict[str, Any] | None:
        """Oldest queued row -> 'running' (state re-checked inside the UPDATE)."""
        conn = self.backend.queue_store()
        if conn is None or not self.backend.ingest_ready():
            return None
        with self.backend.store_lock():
            row = conn.execute(
                "SELECT id, source_ref, path, text, chunk_chars, chunk_overlap,"
                " COALESCE(chunks_done, 0) FROM ingest_jobs"
                " WHERE state = 'queued' ORDER BY id LIMIT 1"
            ).fetchone()
            if row is None:
                return None
            cur = conn.execute(
                "UPDATE ingest_jobs SET state = 'running', updated_at = ?"
                " WHERE id = ? AND state = 'queued'",
                (self._now(), row[0]),
            )
            if cur.rowcount != 1:
                # Lost a claim race to another worker: fail honestly, never
                # double-process the same row.
                conn.commit()
                return None
            conn.commit()
            return {
                "id": row[0],
                "source_ref": row[1],
                "path": row[2],
                "text": row[3],
                "chunk_chars": row[4],
                "chunk_overlap": row[5],
                "chunks_done": row[6],
            }

    def requeue_stuck_running(self, *, worker_live: bool | None = None) -> int:
        """'running' rows the stuck law calls abandoned go back to 'queued'.

        `worker_live` defaults to `_worker_alive()` (background thread OR a
        direct `run_worker()` loop). See `running_job_is_stuck` for the one
        rule; startup recovery passes `worker_live=False`.
        """
        conn = self.backend.queue_store()
        if conn is None:
            return 0
        if worker_live is None:
            worker_live = self._worker_alive()
        with self.backend.store_lock():
            rows = conn.execute(
                "SELECT id, updated_at FROM ingest_jobs WHERE state = 'running'"
            ).fetchall()
            ids = [
                jid
                for jid, updated_at in rows
                if running_job_is_stuck(updated_at, worker_live=worker_live)
            ]
            if not ids:
                return 0
            conn.executemany(
                "UPDATE ingest_jobs SET state = 'queued', updated_at = ?"
                " WHERE id = ? AND state = 'running'",
                [(self._now(), jid) for jid in ids],
            )
            conn.commit()
            return len(ids)

    def status(
        self, *, job_id: int | None = None, source_ref: str | None = None
    ) -> dict[str, Any] | None:
        """Queue view of one job (by id or source_ref); None when unknown.

        The wire carries the job fields minus the `text` blob plus `progress`.
        """
        if (job_id is None) == (source_ref is None):
            raise ValueError("exactly ONE of job_id/source_ref is required")
        conn = self.backend.queue_store()
        if conn is None:
            return None
        columns = (
            "id, source_ref, state, chunks_done, chunks_total, error, path,"
            " chunk_chars, chunk_overlap, created_at, updated_at"
        )
        if job_id is not None:
            if isinstance(job_id, bool) or not isinstance(job_id, int):
                raise ValueError(f"invalid job_id {job_id!r} (expected int)")
            query, params = f"SELECT {columns} FROM ingest_jobs WHERE id = ?", (job_id,)
        else:
            ref = self._validate_ref(source_ref)
            query, params = (
                f"SELECT {columns} FROM ingest_jobs WHERE source_ref = ?",
                (ref,),
            )
        with self.backend.store_lock():
            row = conn.execute(query, params).fetchone()
        return _job_wire(row) if row is not None else None

    def cleanup(self, *, max_age_s: float = DEFAULT_RETENTION_S) -> dict[str, int]:
        """Retention sweep: drop terminal rows older than `max_age_s`."""
        conn = self.backend.queue_store()
        if conn is None:
            return {"deleted": 0}
        with self.backend.store_lock():
            rows = conn.execute(
                "SELECT id, state, updated_at FROM ingest_jobs"
                " WHERE state IN ('done','failed')"
            ).fetchall()
            ids = []
            for jid, _state, updated_at in rows:
                age = job_age_seconds(updated_at)
                if age is not None and age > max_age_s:
                    ids.append(jid)
            if not ids:
                return {"deleted": 0}
            conn.executemany("DELETE FROM ingest_jobs WHERE id = ?", [(i,) for i in ids])
            conn.commit()
        return {"deleted": len(ids)}

    # ── worker internals ──

    def _checkpoint_done(
        self, job_id: int, ref: str, total: int, fingerprint: str
    ) -> int:
        """Committed chunks of a previous attempt of THIS job (resume boundary).

        Trusted only when the checkpoint names this job id, matches the
        freshly derived chunk count AND the chunk-manifest fingerprint — a
        replaced job or changed content renders the old boundary meaningless.
        Any rejected checkpoint (foreign job, stale total, missing/foreign
        fingerprint, unreadable value) is discarded in ONE transaction that
        also clears the source's partial rows (empty batch-0 replace, the
        Replacement-Law) so the restarted run never mixes old and new chunks.
        A missing checkpoint is a plain fresh start (batch 0 replaces there).
        """
        conn = self._store()
        with self.backend.store_lock():
            row = conn.execute(
                "SELECT value FROM idx_meta WHERE key = ?", (_PROGRESS_PREFIX + ref,)
            ).fetchone()
            if row is None:
                return 0
            checkpoint = None
            try:
                checkpoint = json.loads(row[0])
            except (TypeError, ValueError):
                checkpoint = None
            valid = False
            done = 0
            if isinstance(checkpoint, dict) and checkpoint.get("job") == job_id:
                try:
                    done = int(checkpoint.get("done") or 0)
                    ck_total = int(checkpoint.get("total") or 0)
                except (TypeError, ValueError):
                    done = 0
                ck_fp = checkpoint.get("fingerprint")
                valid = (
                    ck_total == total
                    and isinstance(ck_fp, str)
                    and bool(ck_fp)
                    and ck_fp == fingerprint
                    and 0 <= done <= total
                )
            if valid:
                return done
            # Rejected checkpoint: drop it and the stale partial rows in one
            # transaction before the restarted run embeds anything.
            self.backend.write_source_batch(conn, ref, [], [], 0)
            conn.execute(
                "DELETE FROM idx_meta WHERE key = ?", (_PROGRESS_PREFIX + ref,)
            )
            conn.commit()
            return 0

    def _commit_batch(
        self,
        job_id: int,
        ref: str,
        chunks: list[str],
        vectors: list[list[float]],
        start: int,
        total: int,
        fingerprint: str,
    ) -> None:
        """One committed transaction: batch rows + checkpoint + job counters."""
        backend = self.backend
        conn = self._store()
        end = start + len(vectors)
        with backend.store_lock():
            backend.write_source_batch(conn, ref, chunks, vectors, start)
            conn.execute(
                "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
                (
                    _PROGRESS_PREFIX + ref,
                    json.dumps(
                        {
                            "done": end,
                            "total": total,
                            "job": job_id,
                            "fingerprint": fingerprint,
                        }
                    ),
                ),
            )
            conn.execute(
                "UPDATE ingest_jobs SET chunks_done = ?, chunks_total = ?,"
                " updated_at = ? WHERE id = ?",
                (end, total, self._now(), job_id),
            )
            conn.commit()

    def _finalize(self, job_id: int, ref: str, text: str, total: int) -> None:
        """Completion: dedupe marker lands, checkpoint goes, row turns 'done'."""
        backend = self.backend
        conn = self._store()
        with backend.store_lock():
            backend.finalize_source(conn, ref, text)
            conn.execute(
                "DELETE FROM idx_meta WHERE key = ?", (_PROGRESS_PREFIX + ref,)
            )
            conn.execute(
                "UPDATE ingest_jobs SET state = 'done', text = NULL, chunks_done = ?,"
                " chunks_total = ?, error = NULL, updated_at = ? WHERE id = ?",
                (total, total, self._now(), job_id),
            )
            conn.commit()
        self._attempts.pop(job_id, None)
        _LOG.info("ingest: job %d done (%r, %d chunks)", job_id, ref, total)

    def _finish_empty(self, job_id: int) -> None:
        """Nothing ingestable at process time: terminal done, honestly annotated."""
        conn = self._store()
        with self.backend.store_lock():
            conn.execute(
                "UPDATE ingest_jobs SET state = 'done', text = NULL,"
                " chunks_done = 0, chunks_total = 0,"
                " error = 'source empty at process time (nothing ingested)',"
                " updated_at = ? WHERE id = ?",
                (self._now(), job_id),
            )
            conn.commit()

    def _attempt_fail(self, job: Mapping[str, Any], message: str) -> None:
        """MAX_ATTEMPTS attempts, then terminal failed; the checkpoint survives."""
        job_id = int(job["id"])
        attempts = self._attempts.get(job_id, 0) + 1
        self._attempts[job_id] = attempts
        try:
            if attempts >= MAX_ATTEMPTS:
                state = "failed"
                error = "failed after %d attempts: %s" % (attempts, message)
            else:
                state = "queued"
                error = "attempt %d/%d failed: %s" % (attempts, MAX_ATTEMPTS, message)
            conn = self._store()
            with self.backend.store_lock():
                conn.execute(
                    "UPDATE ingest_jobs SET state = ?, error = ?, updated_at = ?"
                    " WHERE id = ?",
                    (state, error[:400], self._now(), job_id),
                )
                conn.commit()
            if (
                state == "queued"
                and self.retry_delay > 0
                and not self._worker_stop.is_set()
            ):
                time.sleep(min(self.retry_delay * attempts, 10.0))
        except (sqlite3.Error, RuntimeError):
            _LOG.warning("ingest: attempt bookkeeping failed for job %s", job_id)

    def process_job(self, job: Mapping[str, Any]) -> None:
        """Worker body: derive chunks, reconcile checkpoint, embed batch-wise, commit."""
        job_id = int(job["id"])
        ref = str(job["source_ref"])
        backend = self.backend
        total = 0
        try:
            conn = backend.queue_store()
            if conn is None:
                raise RuntimeError("ingest store is not available")
            text = job.get("text") or ""
            if not str(text).strip() and job.get("path"):
                text = backend.read_source(job["path"])
            text = str(text or "")
            chunks: list[str] = []
            if text.strip():
                chunks = list(
                    backend.prepare_chunks(
                        text,
                        chunk_chars=int(job.get("chunk_chars") or 1200),
                        chunk_overlap=int(job.get("chunk_overlap") or 0),
                        path=job.get("path"),
                        source_ref=ref,
                    )
                )
            if not chunks:
                self._finish_empty(job_id)
                return
            total = len(chunks)
            fingerprint = manifest_fingerprint(chunks)
            done = self._checkpoint_done(job_id, ref, total, fingerprint)
            with backend.store_lock():
                conn.execute(
                    "UPDATE ingest_jobs SET chunks_total = ?, chunks_done = ?,"
                    " updated_at = ? WHERE id = ?",
                    (total, done, self._now(), job_id),
                )
                conn.commit()
            batch = max(1, int(backend.embed_batch_size() or 1))
            for start in range(done, total, batch):
                window = chunks[start:start + batch]
                vectors = backend.embed_batch(window)
                if len(vectors) != len(window):
                    raise RuntimeError(
                        "embedding count mismatch: %d != %d"
                        % (len(vectors), len(window))
                    )
                self._commit_batch(
                    job_id, ref, chunks, vectors, start, total, fingerprint
                )
        except Exception as exc:
            self._attempt_fail(job, "%s: %s" % (type(exc).__name__, exc))
            return
        self._finalize(job_id, ref, text, total)

    # ── worker loop / thread lifecycle ──

    def _worker_alive(self) -> bool:
        """True when a worker thread OR a direct `run_worker()` loop is active.

        A direct `run_worker()` call on the caller's thread is a live worker
        too: treating it as dead made its cycle sweep requeue fresh rows held
        by other workers (double processing of the same source_ref).
        """
        worker = self._worker
        if worker is not None and worker.is_alive():
            return True
        with self._runs_lock:
            return self._active_runs > 0

    def run_worker(self, *, stop: threading.Event | None = None, max_jobs: int | None = None) -> dict[str, int]:
        """Drain the queue: sweep, claim, process, repeat; returns `{"processed": n}`.

        `processed` counts the claimed attempts handled in this run (a job that
        fails an attempt is claimed again, so retries count).
        """
        stop_event = stop if stop is not None else self._worker_stop
        processed = 0
        with self._runs_lock:
            self._active_runs += 1
        try:
            while not stop_event.is_set():
                self.requeue_stuck_running()
                claim = self.claim_fn or self.claim_next
                job = claim()
                if job is None:
                    break
                try:
                    self.process_job(job)
                except Exception as exc:  # one job must never kill the worker
                    _LOG.warning(
                        "ingest: job %s crashed out of band: %s: %s",
                        job.get("id"),
                        type(exc).__name__,
                        exc,
                    )
                    self._attempt_fail(
                        job, "worker crash: %s: %s" % (type(exc).__name__, exc)
                    )
                processed += 1
                if max_jobs is not None and processed >= max_jobs:
                    break
        finally:
            with self._runs_lock:
                self._active_runs -= 1
        return {"processed": processed}

    def _worker_loop(self) -> None:
        try:
            self.run_worker()
        except Exception as exc:
            _LOG.warning("ingest worker stopped by %s: %s", type(exc).__name__, exc)

    def start_worker(self) -> None:
        """Lazy daemon worker, ONE per queue instance (respawns when it exited)."""
        if self._worker_stop.is_set():
            return
        with self._worker_start_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(
                target=self._worker_loop, name="memrack-ingest-worker", daemon=True
            )
            self._worker.start()

    def shutdown(self) -> None:
        """Stop the worker; queued/running rows survive for the next activate()."""
        self._worker_stop.set()
        worker = self._worker
        if (
            worker is not None
            and worker.is_alive()
            and worker is not threading.current_thread()
        ):
            worker.join(timeout=2.0)
        if worker is not None and not worker.is_alive():
            self._worker = None

    def activate(self, *, cleanup: bool = True) -> dict[str, int]:
        """Initialize-time recovery: clear stop, requeue abandoned rows, sweep, wake."""
        self._worker_stop.clear()
        self._attempts.clear()
        requeued = self.requeue_stuck_running(worker_live=False)
        cleaned = 0
        if cleanup:
            cleaned = int(self.cleanup().get("deleted", 0))
        if requeued:
            _LOG.info("ingest: %d abandoned running job(s) requeued", requeued)
        self.start_worker()
        return {"requeued": requeued, "cleaned": cleaned}


def ingest_status(
    backend: Any, *, job_id: int | None = None, source_ref: str | None = None
) -> dict[str, Any] | None:
    """Queue status of one job by id or source_ref; None when unknown."""
    return IngestQueue(backend, auto_start=False).status(
        job_id=job_id, source_ref=source_ref
    )
