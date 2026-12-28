"""tests/core/ltm/test_ingest.py — ingest queue/worker (L8) + vec async coupling.

The generic queue laws run against a FakeIngestBackend (in-memory sqlite store,
line chunker, fake embedder — no network, no sqlite-vec). The async contracts
(C1-C7 ported) run against the real VecBackend store with an injected fake
embedder and an injected claim function instead of monkeypatch teardown games.

C1: flag OFF (default) = synchronous, zero queue rows.
C4: threshold 64 stays sync / 65 queues (exact queued shape).
C3/C2: worker completes batch-wise with checkpoints, dedupe marker + heat laws.
C5: failed attempt resumes at the committed batch boundary; 3 attempts then
    terminal failed; abandoned running rows requeue at initialize.
C7: re-ingest of the same source_ref replaces the queued row.
"""

import hashlib
import json
import pathlib
import sqlite3
import threading
import types
import time

import pytest

from memrack_core.kernel.contracts import INGEST_JOB_FIELDS, utc_now_iso
from memrack_core.kernel.config import LtmConfig
from memrack_core.ltm.backends.vec import VecBackend
from memrack_core.ltm.ingest import (
    DEFAULT_RETENTION_S,
    INGEST_JOBS_DDL,
    MAX_ATTEMPTS,
    STALE_RUNNING_S,
    SYNC_CHUNK_LIMIT,
    IngestQueue,
    ensure_schema,
    ingest_async_enabled,
    ingest_status,
    job_age_seconds,
    manifest_fingerprint,
    running_job_is_stuck,
)

_LEGACY_COLUMNS = [
    "id",
    "source_ref",
    "path",
    "text",
    "chunk_chars",
    "chunk_overlap",
    "state",
    "chunks_done",
    "chunks_total",
    "error",
    "created_at",
    "updated_at",
]


# ── fakes / helpers ──────────────────────────────────────────────────────────


class _EmbedLog:
    """Fake embedder: deterministic dim-4 vectors + a per-call window log."""

    def __init__(self, fail_calls=None, fail_all=False, fail_when=None, dim=4):
        self.calls = []
        self.fail_calls = set(fail_calls or ())
        self.fail_all = fail_all
        self.fail_when = fail_when
        self.dim = dim

    def __call__(self, texts, timeout=300):
        if list(texts) == ["memrack dimension probe"]:
            return [[0.1, 0.2, 0.3, 0.4]]
        self.calls.append(list(texts))
        if self.fail_all or len(self.calls) in self.fail_calls:
            raise RuntimeError("embedder down (fake)")
        if self.fail_when is not None and any(self.fail_when(t) for t in texts):
            raise RuntimeError("embedder refused (fake)")
        return [
            [float(len(t)) % 7 / 7, 0.5, 0.25] + [0.0] * (self.dim - 3)
            for t in texts
        ]


class FakeIngestBackend:
    """Generic queue target exposing the public ingest coupling surface."""

    def __init__(self, *, ready=True, batch=32, embedder=None, header=None):
        self.name = "fake"
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE chunks (source_ref TEXT NOT NULL, chunk_idx INTEGER NOT NULL,"
            " content TEXT NOT NULL, vec TEXT, PRIMARY KEY(source_ref, chunk_idx))"
        )
        self._conn.execute("CREATE TABLE idx_meta (key TEXT PRIMARY KEY, value TEXT)")
        self._conn.commit()
        ensure_schema(self._conn)
        self._lock = threading.RLock()
        self._ready = ready
        self._batch = batch
        self._embedder = embedder or _EmbedLog()
        self._header = header
        self.prepare_calls = []
        self.batches = []
        self.finalized = []
        self.reads = []

    # backend protocol used by the queue ──

    def queue_store(self):
        return self._conn

    def store_lock(self):
        return self._lock

    def ingest_ready(self):
        return self._ready

    def embed_batch_size(self):
        return self._batch

    def embed_batch(self, texts):
        return self._embedder(list(texts))

    def read_source(self, path, pages=None):
        self.reads.append(str(path))
        return pathlib.Path(path).read_text(encoding="utf-8")

    def prepare_chunks(
        self, text, *, chunk_chars=1200, chunk_overlap=0, path=None, source_ref=None
    ):
        self.prepare_calls.append(
            {
                "chunk_chars": chunk_chars,
                "chunk_overlap": chunk_overlap,
                "path": path,
                "source_ref": source_ref,
            }
        )
        chunks = [line for line in str(text).split("\n") if line.strip()]
        if path is not None and self._header:
            chunks = ["[%s] %s" % (self._header, chunk) for chunk in chunks]
        return chunks

    def write_source_batch(self, conn, source_ref, chunks, vectors, start):
        replaced = 0
        if start == 0:
            replaced = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_ref = ?", (source_ref,)
            ).fetchone()[0]
            conn.execute("DELETE FROM chunks WHERE source_ref = ?", (source_ref,))
        for offset, (chunk, vector) in enumerate(
            zip(chunks[start:start + len(vectors)], vectors)
        ):
            conn.execute(
                "INSERT OR REPLACE INTO chunks(source_ref, chunk_idx, content, vec)"
                " VALUES(?, ?, ?, ?)",
                (source_ref, start + offset, chunk, repr(vector)),
            )
        if vectors:
            # an empty start-0 call is a discard (Replacement-Law), not a batch
            self.batches.append((source_ref, start, len(vectors)))
        return replaced

    def finalize_source(self, conn, source_ref, text):
        conn.execute(
            "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
            ("src_hash:" + source_ref, hashlib.sha256(text.encode("utf-8")).hexdigest()),
        )
        self.finalized.append(source_ref)

    # test helpers ──

    def chunks_of(self, source_ref):
        return self._conn.execute(
            "SELECT chunk_idx, content FROM chunks WHERE source_ref = ? ORDER BY chunk_idx",
            (source_ref,),
        ).fetchall()

    def meta(self, key):
        row = self._conn.execute(
            "SELECT value FROM idx_meta WHERE key = ?", (key,)
        ).fetchone()
        return row[0] if row else None

    def job_row(self, job_id):
        return self._conn.execute(
            "SELECT state, chunks_done, chunks_total, error, text FROM ingest_jobs"
            " WHERE id = ?",
            (job_id,),
        ).fetchone()


def _text(n, tag="LINE"):
    return "\n".join("%s %03d" % (tag, i) for i in range(n))


def _stamp_ago(seconds):
    t = time.time() - seconds
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t)) + ".%06dZ" % int(
        (t % 1) * 1e6
    )


def _queue(backend=None, **kwargs):
    kwargs.setdefault("retry_delay", 0.0)
    return IngestQueue(backend or FakeIngestBackend(), **kwargs)


def _plant_job(backend, *, ref, state, text=None, path=None, done=0, total=0,
               error=None, created=None, updated=None):
    now = utc_now_iso()
    backend.queue_store().execute(
        "INSERT OR REPLACE INTO ingest_jobs(source_ref, path, text, chunk_chars,"
        " chunk_overlap, state, chunks_done, chunks_total, error, created_at,"
        " updated_at) VALUES(?, ?, ?, 1200, 0, ?, ?, ?, ?, ?, ?)",
        (ref, path, text, state, done, total, error, created or now, updated or now),
    )
    backend.queue_store().commit()
    return backend.queue_store().execute(
        "SELECT id FROM ingest_jobs WHERE source_ref = ?", (ref,)
    ).fetchone()[0]


# ── schema / config switch ───────────────────────────────────────────────────


def test_ensure_schema_creates_the_legacy_ingest_jobs_columns():
    conn = sqlite3.connect(":memory:")
    ensure_schema(conn)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(ingest_jobs)")]
    assert cols == _LEGACY_COLUMNS
    assert "CREATE TABLE IF NOT EXISTS ingest_jobs" in INGEST_JOBS_DDL


def test_ensure_schema_is_idempotent():
    conn = sqlite3.connect(":memory:")
    ensure_schema(conn)
    ensure_schema(conn)
    cols = [row[1] for row in conn.execute("PRAGMA table_info(ingest_jobs)")]
    assert cols == _LEGACY_COLUMNS


def test_schema_enforces_state_check_and_unique_source_ref():
    conn = sqlite3.connect(":memory:")
    ensure_schema(conn)
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute(
            "INSERT INTO ingest_jobs(source_ref, state) VALUES('a', 'bogus')"
        )
    conn.execute("INSERT INTO ingest_jobs(source_ref, state) VALUES('a', 'queued')")
    with pytest.raises(sqlite3.IntegrityError):
        conn.execute("INSERT INTO ingest_jobs(source_ref, state) VALUES('a', 'queued')")


def test_ingest_async_enabled_defaults_off():
    assert ingest_async_enabled({}) is False
    assert ingest_async_enabled(None) is False
    assert ingest_async_enabled({"vec_ingest_async": False}) is False
    assert ingest_async_enabled({"vec_ingest_async": "false"}) is False
    assert ingest_async_enabled({"vec_ingest_async": "0"}) is False
    assert ingest_async_enabled(LtmConfig()) is False


def test_ingest_async_enabled_parses_truthy_values():
    for value in (True, "true", "TRUE", "yes", "on", "1"):
        assert ingest_async_enabled({"vec_ingest_async": value}) is True, value
    assert ingest_async_enabled(LtmConfig(vec_ingest_async=True)) is True


def test_constants_match_the_frozen_contract():
    assert SYNC_CHUNK_LIMIT == 64
    assert MAX_ATTEMPTS == 3
    assert STALE_RUNNING_S == 15 * 60
    assert DEFAULT_RETENTION_S == 7 * 86400


def test_job_age_seconds_parses_dotted_and_glued_stamps():
    dotted = _stamp_ago(120)
    assert 119 <= job_age_seconds(dotted) <= 130
    glued = time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(time.time() - 60))
    glued = glued + "%06dZ" % 12345
    assert 59 <= job_age_seconds(glued) <= 70
    assert job_age_seconds("not-a-stamp") is None
    assert job_age_seconds(None) is None


# ── enqueue ──────────────────────────────────────────────────────────────────


def test_enqueue_returns_the_queued_wire():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text="one\ntwo\nthree", chunks_est=3)
    assert out == {
        "status": "queued",
        "source_ref": "wiki:a.md",
        "job_id": out["job_id"],
        "chunks_est": 3,
        "chunks_total": 3,
        "chunks_done": 0,
        "queue_len": 1,
    }
    row = backend.job_row(out["job_id"])
    assert row == ("queued", 0, 3, None, "one\ntwo\nthree")


def test_enqueue_needs_a_text_snapshot_or_a_path():
    q = _queue(auto_start=False)
    with pytest.raises(ValueError, match="text or path"):
        q.enqueue("wiki:a.md")
    backend = FakeIngestBackend()
    q2 = _queue(backend, auto_start=False)
    path_only = q2.enqueue("wiki:only-path.md", path="/tmp/only.md")
    assert backend.job_row(path_only["job_id"])[4] is None
    both = q2.enqueue("wiki:both.md", text="snapshot", path="/tmp/both.md")
    assert both["status"] == "queued"
    assert backend.job_row(both["job_id"])[4] == "snapshot"


def test_enqueue_validates_source_ref():
    q = _queue(auto_start=False)
    with pytest.raises(ValueError, match="source_ref"):
        q.enqueue("", text="x")
    with pytest.raises(ValueError, match="source_ref"):
        q.enqueue(None, text="x")


def test_enqueue_requires_an_open_store():
    class NoStore(FakeIngestBackend):
        def queue_store(self):
            return None

    q = _queue(NoStore(), auto_start=False)
    with pytest.raises(RuntimeError, match="ingest store"):
        q.enqueue("wiki:a.md", text="x")


def test_enqueue_replaces_a_queued_row_for_the_same_ref():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    first = q.enqueue("wiki:a.md", text="alpha", chunks_est=1)
    second = q.enqueue("wiki:a.md", text="beta", chunks_est=2)
    assert second["job_id"] != first["job_id"]
    assert second["queue_len"] == 1
    assert backend.queue_store().execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE source_ref = 'wiki:a.md'"
    ).fetchone()[0] == 1
    assert backend.job_row(second["job_id"])[2] == 2


def test_enqueue_replaces_a_done_row_with_a_new_source():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    jid = _plant_job(backend, ref="wiki:a.md", state="done", text=None, done=3, total=3)
    out = q.enqueue("wiki:a.md", text="new content", chunks_est=4)
    assert out["status"] == "queued"
    assert out["job_id"] != jid
    assert out["queue_len"] == 1
    assert backend.job_row(out["job_id"]) == ("queued", 0, 4, None, "new content")


def test_enqueue_while_running_answers_running_instead_of_orphaning():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    jid = _plant_job(backend, ref="wiki:a.md", state="running", text="old", done=4, total=9)
    out = q.enqueue("wiki:a.md", text="new", chunks_est=7)
    assert out == {
        "status": "running",
        "source_ref": "wiki:a.md",
        "job_id": jid,
        "chunks_total": 9,
        "chunks_done": 4,
        "queue_len": 0,
    }
    assert backend.queue_store().execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE source_ref = 'wiki:a.md'"
    ).fetchone()[0] == 1
    assert backend.job_row(jid) == ("running", 4, 9, None, "old")


def test_enqueue_replaces_a_stale_running_row():
    backend = FakeIngestBackend()
    jid = _plant_job(
        backend, ref="wiki:stale.md", state="running", text="old", done=4, total=9,
        updated=_stamp_ago(STALE_RUNNING_S + 300),
    )
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:stale.md", text="new", chunks_est=7)
    assert out["status"] == "queued"
    assert out["job_id"] != jid
    assert out["queue_len"] == 1
    assert backend.job_row(out["job_id"]) == ("queued", 0, 7, None, "new")
    assert backend.queue_store().execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE source_ref = 'wiki:stale.md'"
    ).fetchone()[0] == 1


def test_enqueue_drops_a_stale_checkpoint():
    backend = FakeIngestBackend()
    backend.queue_store().execute(
        "INSERT INTO idx_meta(key, value) VALUES('src_progress:wiki:a.md', '{\"done\": 2}')"
    )
    backend.queue_store().commit()
    q = _queue(backend, auto_start=False)
    q.enqueue("wiki:a.md", text="fresh", chunks_est=1)
    assert backend.meta("src_progress:wiki:a.md") is None


# ── claim_next ───────────────────────────────────────────────────────────────


def test_claim_next_marks_the_oldest_queued_row_running():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    first = q.enqueue("wiki:a.md", text="alpha", chunks_est=1)
    second = q.enqueue("wiki:b.md", text="beta", chunks_est=2)
    job = q.claim_next()
    assert job["id"] == first["job_id"]
    assert job["source_ref"] == "wiki:a.md"
    assert job["text"] == "alpha"
    assert job["chunk_chars"] == 1200
    assert job["chunk_overlap"] == 0
    assert backend.job_row(first["job_id"])[0] == "running"
    assert backend.job_row(second["job_id"])[0] == "queued"


def test_claim_next_returns_none_on_empty_queue():
    assert _queue(auto_start=False).claim_next() is None


def test_claim_next_returns_none_when_the_embedder_is_not_ready():
    backend = FakeIngestBackend(ready=False)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text="alpha", chunks_est=1)
    assert q.claim_next() is None
    assert backend.job_row(out["job_id"]) == ("queued", 0, 1, None, "alpha")
    assert q.status(source_ref="wiki:a.md")["error"] is None


def test_claim_next_loses_the_race_honestly():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    q.enqueue("wiki:a.md", text="alpha", chunks_est=1)

    class RaceConn:
        """Another worker wins the claim between SELECT and UPDATE."""

        def __init__(self, conn):
            self._conn = conn

        def execute(self, sql, params=()):
            if sql.lstrip().upper().startswith(
                "UPDATE INGEST_JOBS SET STATE = 'RUNNING'"
            ):
                self._conn.execute(
                    "UPDATE ingest_jobs SET state = 'running'"
                    " WHERE id = ? AND state = 'queued'",
                    (params[1],),
                )
                return types.SimpleNamespace(rowcount=0)
            return self._conn.execute(sql, params)

        def commit(self):
            self._conn.commit()

    racy = FakeIngestBackend()
    racy.queue_store = lambda: RaceConn(backend.queue_store())
    q2 = IngestQueue(racy, retry_delay=0.0, auto_start=False)
    assert q2.claim_next() is None
    assert backend.job_row(1)[0] == "running"


# ── requeue sweep ────────────────────────────────────────────────────────────


def test_requeue_stuck_running_without_worker_requeues_every_running_row():
    backend = FakeIngestBackend()
    jid = _plant_job(backend, ref="wiki:a.md", state="running", text="x", total=5)
    q = _queue(backend, auto_start=False)
    assert q.requeue_stuck_running(worker_live=False) == 1
    assert backend.job_row(jid)[0] == "queued"


def test_requeue_keeps_a_fresh_row_of_a_live_worker():
    backend = FakeIngestBackend()
    jid = _plant_job(
        backend, ref="wiki:live.md", state="running", text="x", done=32, total=65,
        updated=_stamp_ago(30),
    )
    q = _queue(backend, auto_start=False)
    assert q.requeue_stuck_running(worker_live=True) == 0
    assert backend.job_row(jid)[0] == "running"


def test_requeue_sweeps_a_stale_row_even_with_a_live_worker():
    backend = FakeIngestBackend()
    jid = _plant_job(
        backend, ref="wiki:stale.md", state="running", text="x", done=32, total=65,
        updated=_stamp_ago(STALE_RUNNING_S + 300),
    )
    q = _queue(backend, auto_start=False)
    assert q.requeue_stuck_running(worker_live=True) == 1
    assert backend.job_row(jid)[0] == "queued"


def test_requeue_ignores_queued_and_terminal_rows():
    backend = FakeIngestBackend()
    _plant_job(backend, ref="wiki:q.md", state="queued", text="x")
    _plant_job(backend, ref="wiki:d.md", state="done", text=None)
    _plant_job(backend, ref="wiki:f.md", state="failed", text=None, error="x")
    q = _queue(backend, auto_start=False)
    assert q.requeue_stuck_running(worker_live=False) == 0


def test_running_job_stuck_law_is_one_rule():
    fresh = _stamp_ago(30)
    stale = _stamp_ago(STALE_RUNNING_S + 300)
    assert running_job_is_stuck(fresh, worker_live=False) is True
    assert running_job_is_stuck(fresh, worker_live=True) is False
    assert running_job_is_stuck(stale, worker_live=True) is True
    assert running_job_is_stuck(stale, worker_live=False) is True
    assert running_job_is_stuck("not-a-stamp", worker_live=True) is False
    assert running_job_is_stuck("not-a-stamp", worker_live=False) is True
    assert running_job_is_stuck(None, worker_live=True) is False


def test_run_worker_never_requeues_a_fresh_row_of_another_worker():
    backend = FakeIngestBackend()
    jid = _plant_job(
        backend, ref="wiki:busy.md", state="running", text="held", done=1, total=2,
        updated=_stamp_ago(30),
    )
    q = _queue(backend, auto_start=False)
    assert q.run_worker() == {"processed": 0}
    assert backend.job_row(jid)[0] == "running"
    assert backend.chunks_of("wiki:busy.md") == []


def test_run_worker_requeues_a_stale_row_of_a_live_worker():
    backend = FakeIngestBackend()
    jid = _plant_job(
        backend, ref="wiki:stale.md", state="running", text=_text(2), done=0, total=2,
        updated=_stamp_ago(STALE_RUNNING_S + 300),
    )
    q = _queue(backend, auto_start=False)
    assert q.run_worker() == {"processed": 1}
    assert backend.job_row(jid)[0] == "done"
    assert [c for c, _ in backend.chunks_of("wiki:stale.md")] == [0, 1]


def test_two_workers_claiming_the_same_job_exactly_one_wins():
    backend = FakeIngestBackend(batch=2)
    q1 = _queue(backend, auto_start=False)
    q2 = _queue(backend, auto_start=False)
    out = q1.enqueue("wiki:race.md", text=_text(3), chunks_est=3)
    barrier = threading.Barrier(2)
    results = []
    results_lock = threading.Lock()

    def claim(queue):
        barrier.wait(timeout=5.0)
        job = queue.claim_next()
        with results_lock:
            results.append(job)

    threads = [threading.Thread(target=claim, args=(q,)) for q in (q1, q2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=5.0)
    winners = [job for job in results if job is not None]
    assert len(winners) == 1
    assert winners[0]["id"] == out["job_id"]
    assert backend.job_row(out["job_id"])[0] == "running"


def test_shutdown_never_forgets_a_worker_that_still_runs():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    gate = threading.Event()
    q.claim_fn = lambda: (gate.wait(3.0), None)[1]
    q.start_worker()
    worker = q._worker
    assert worker is not None and worker.is_alive()
    q.shutdown()
    assert worker.is_alive()          # still parked in the claim gate
    assert q._worker is worker        # the reference is kept: no second worker
    gate.set()
    worker.join(2.0)
    assert not worker.is_alive()


# ── worker: enqueue -> process -> done ───────────────────────────────────────


def test_run_worker_processes_queued_jobs_in_id_order():
    backend = FakeIngestBackend(batch=2)
    q = _queue(backend, auto_start=False)
    q.enqueue("wiki:a.md", text=_text(3), chunks_est=3)
    q.enqueue("wiki:b.md", text=_text(5, "OTHER"), chunks_est=5)
    summary = q.run_worker()
    assert summary == {"processed": 2}
    assert [c for c, _ in backend.chunks_of("wiki:a.md")] == [0, 1, 2]
    assert [c for c, _ in backend.chunks_of("wiki:b.md")] == [0, 1, 2, 3, 4]
    assert backend.finalized == ["wiki:a.md", "wiki:b.md"]
    done = backend.job_row(1)
    assert done[0] == "done" and done[1] == 3 and done[2] == 3
    assert done[3] is None and done[4] is None  # error cleared, text blob dropped
    assert backend.meta("src_progress:wiki:a.md") is None
    assert backend.meta("src_hash:wiki:a.md") == hashlib.sha256(
        _text(3).encode("utf-8")
    ).hexdigest()


def test_run_worker_batches_by_the_backend_batch_size():
    backend = FakeIngestBackend(batch=2)
    q = _queue(backend, auto_start=False)
    q.enqueue("wiki:a.md", text=_text(5), chunks_est=5)
    q.run_worker()
    assert backend.batches == [("wiki:a.md", 0, 2), ("wiki:a.md", 2, 2), ("wiki:a.md", 4, 1)]


def test_run_worker_honors_max_jobs():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    a = q.enqueue("wiki:a.md", text=_text(2), chunks_est=2)
    b = q.enqueue("wiki:b.md", text=_text(2, "B"), chunks_est=2)
    assert q.run_worker(max_jobs=1) == {"processed": 1}
    assert backend.job_row(a["job_id"])[0] == "done"
    assert backend.job_row(b["job_id"])[0] == "queued"


def test_run_worker_stops_before_claiming_when_stop_is_set():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text=_text(2), chunks_est=2)
    stop = threading.Event()
    stop.set()
    assert q.run_worker(stop=stop) == {"processed": 0}
    assert backend.job_row(out["job_id"])[0] == "queued"


def test_run_worker_uses_the_injected_claim_function():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False, claim_fn=lambda: None)
    out = q.enqueue("wiki:a.md", text=_text(2), chunks_est=2)
    assert q.run_worker() == {"processed": 0}
    assert backend.job_row(out["job_id"])[0] == "queued"
    q.claim_fn = None
    assert q.run_worker() == {"processed": 1}
    assert backend.job_row(out["job_id"])[0] == "done"


def test_process_job_forwards_chunk_params_and_sidecar_fields():
    backend = FakeIngestBackend(header="Ostermann-Urteil")
    q = _queue(backend, auto_start=False)
    out = q.enqueue(
        "wiki:quelle.md", path="/tmp/quelle.md", text=_text(2), chunk_chars=900,
        chunk_overlap=50, chunks_est=2,
    )
    q.run_worker()
    assert backend.prepare_calls == [
        {
            "chunk_chars": 900,
            "chunk_overlap": 50,
            "path": "/tmp/quelle.md",
            "source_ref": "wiki:quelle.md",
        }
    ]
    assert backend.job_row(out["job_id"])[0] == "done"
    assert backend.chunks_of("wiki:quelle.md")[0][1].startswith("[Ostermann-Urteil] ")


def test_worker_rereads_the_path_when_the_row_text_is_lost(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("line one\nline two", encoding="utf-8")
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:doc.md", path=str(doc), text="placeholder", chunks_est=2)
    backend.queue_store().execute(
        "UPDATE ingest_jobs SET text = NULL WHERE id = ?", (out["job_id"],)
    )
    backend.queue_store().commit()
    q.run_worker()
    assert backend.reads == [str(doc)]
    assert [c for c, _ in backend.chunks_of("wiki:doc.md")] == [0, 1]
    assert backend.job_row(out["job_id"])[0] == "done"


def test_empty_source_at_process_time_is_terminal_done_with_a_note():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:empty.md", text="   \n  ", chunks_est=0)
    q.run_worker()
    row = backend.job_row(out["job_id"])
    assert row[0] == "done"
    assert row[1] == 0 and row[2] == 0
    assert row[3] == "source empty at process time (nothing ingested)"
    assert row[4] is None
    assert backend.chunks_of("wiki:empty.md") == []


def test_worker_auto_starts_on_enqueue_when_enabled():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=True)
    try:
        out = q.enqueue("wiki:a.md", text=_text(3), chunks_est=3)
        deadline = time.time() + 5
        while time.time() < deadline:
            if backend.job_row(out["job_id"])[0] == "done":
                break
            time.sleep(0.01)
        assert backend.job_row(out["job_id"])[0] == "done"
        assert len(backend.chunks_of("wiki:a.md")) == 3
    finally:
        q.shutdown()


def test_enqueue_with_auto_start_off_keeps_the_row_queued():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text=_text(3), chunks_est=3)
    time.sleep(0.05)
    assert backend.job_row(out["job_id"])[0] == "queued"
    assert q.run_worker() == {"processed": 1}


# ── checkpoints / resume / attempts ──────────────────────────────────────────


def test_checkpoint_survives_an_attempt_failure_and_resume_continues():
    embed = _EmbedLog(fail_calls={2})
    backend = FakeIngestBackend(batch=2, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:r.md", text=_text(5), chunks_est=5)
    # attempt 1: batch 0 commits (2 chunks), batch 1 fails -> back to queued
    q.run_worker(max_jobs=1)
    row = backend.job_row(out["job_id"])
    assert row[0] == "queued"
    assert row[1] == 2 and row[2] == 5
    assert row[3].startswith("attempt 1/3 failed: RuntimeError: embedder down")
    checkpoint = backend.meta("src_progress:wiki:r.md")
    assert json.loads(checkpoint) == {
        "done": 2,
        "total": 5,
        "job": out["job_id"],
        "fingerprint": manifest_fingerprint(_text(5).split("\n")),
    }
    assert [c for c, _ in backend.chunks_of("wiki:r.md")] == [0, 1]

    # attempt 2: resumes at chunk 2 (no re-embed of 0..1), completes all 5
    assert q.run_worker() == {"processed": 1}
    assert len(embed.calls) == 4  # [0,1] ok, [2,3] fail, [2,3] ok, [4] ok
    assert embed.calls[2] == [_text(5).split("\n")[2], _text(5).split("\n")[3]]
    assert [c for c, _ in backend.chunks_of("wiki:r.md")] == [0, 1, 2, 3, 4]
    assert backend.job_row(out["job_id"])[0] == "done"
    assert backend.meta("src_progress:wiki:r.md") is None


def test_checkpoint_of_a_foreign_job_id_is_ignored():
    embed = _EmbedLog()
    backend = FakeIngestBackend(batch=2, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:r.md", text=_text(5), chunks_est=5)
    backend.queue_store().execute(
        "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
        ("src_progress:wiki:r.md", '{"done": 4, "total": 5, "job": 999999}'),
    )
    backend.queue_store().commit()
    q.run_worker()
    assert backend.batches[0] == ("wiki:r.md", 0, 2)
    assert backend.job_row(out["job_id"])[0] == "done"


def test_checkpoint_with_a_stale_total_is_ignored():
    backend = FakeIngestBackend(batch=2)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:r.md", text=_text(5), chunks_est=5)
    backend.queue_store().execute(
        "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
        ("src_progress:wiki:r.md", '{"done": 4, "total": 9, "job": %d}' % out["job_id"]),
    )
    backend.queue_store().commit()
    q.run_worker()
    assert backend.batches[0] == ("wiki:r.md", 0, 2)
    assert backend.job_row(out["job_id"])[0] == "done"


def test_resume_with_changed_manifest_restarts_from_zero(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text(_text(5, "ALFA"), encoding="utf-8")
    embed = _EmbedLog(fail_calls={2})
    backend = FakeIngestBackend(batch=2, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:doc.md", path=str(doc), chunks_est=5)
    assert q.run_worker(max_jobs=1) == {"processed": 1}
    row = backend.job_row(out["job_id"])
    assert row[0] == "queued" and row[1] == 2 and row[2] == 5
    assert [c for c, _ in backend.chunks_of("wiki:doc.md")] == [0, 1]

    # Same chunk count, changed content: the old boundary is meaningless.
    doc.write_text(_text(5, "BETA"), encoding="utf-8")
    assert q.run_worker() == {"processed": 1}
    assert backend.job_row(out["job_id"])[0] == "done"
    rows = backend.chunks_of("wiki:doc.md")
    assert [c for c, _ in rows] == [0, 1, 2, 3, 4]
    assert all("BETA" in content for _c, content in rows)
    assert backend.batches == [
        ("wiki:doc.md", 0, 2),
        ("wiki:doc.md", 0, 2),
        ("wiki:doc.md", 2, 2),
        ("wiki:doc.md", 4, 1),
    ]
    assert embed.calls[2] == ["BETA 000", "BETA 001"]


def test_checkpoint_without_a_manifest_fingerprint_is_ignored():
    embed = _EmbedLog()
    backend = FakeIngestBackend(batch=2, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:r.md", text=_text(5), chunks_est=5)
    backend.queue_store().execute(
        "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
        ("src_progress:wiki:r.md", '{"done": 4, "total": 5, "job": %d}' % out["job_id"]),
    )
    backend.queue_store().commit()
    q.run_worker()
    assert backend.batches[0] == ("wiki:r.md", 0, 2)
    assert [c for c, _ in backend.chunks_of("wiki:r.md")] == [0, 1, 2, 3, 4]
    assert backend.job_row(out["job_id"])[0] == "done"


def test_rejected_checkpoint_discards_partial_rows_before_restart(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text(_text(5, "ALFA"), encoding="utf-8")
    embed = _EmbedLog(fail_calls={2, 3})
    backend = FakeIngestBackend(batch=2, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:doc.md", path=str(doc), chunks_est=5)
    assert q.run_worker(max_jobs=1) == {"processed": 1}
    assert [c for c, _ in backend.chunks_of("wiki:doc.md")] == [0, 1]

    doc.write_text(_text(5, "BETA"), encoding="utf-8")
    assert q.run_worker(max_jobs=1) == {"processed": 1}  # restart fails at batch 0
    assert backend.chunks_of("wiki:doc.md") == []
    assert backend.meta("src_progress:wiki:doc.md") is None
    assert backend.job_row(out["job_id"])[0] == "queued"


def test_three_failed_attempts_then_terminal_failed():
    embed = _EmbedLog(fail_all=True)
    backend = FakeIngestBackend(batch=32, embedder=embed)
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:doomed.md", text=_text(65), chunks_est=65)
    assert q.run_worker() == {"processed": 3}
    row = backend.job_row(out["job_id"])
    assert row[0] == "failed"
    assert row[3].startswith("failed after 3 attempts")
    assert row[1] == 0 and row[2] == 65
    assert len(embed.calls) == 3
    assert backend.chunks_of("wiki:doomed.md") == []
    assert q.counts() == {"failed": 1}


def test_a_failing_job_never_stops_the_next_job():
    embed = _EmbedLog(fail_when=lambda text: text.startswith("DOOMED"))
    backend = FakeIngestBackend(batch=32, embedder=embed)
    q = _queue(backend, auto_start=False)
    doomed = q.enqueue("wiki:doomed.md", text="DOOMED line", chunks_est=1)
    good = q.enqueue("wiki:good.md", text=_text(2), chunks_est=2)
    assert q.run_worker() == {"processed": 4}
    assert backend.job_row(doomed["job_id"])[0] == "failed"
    assert backend.job_row(good["job_id"])[0] == "done"


def test_retry_delay_is_zero_in_test_queues_and_capped_in_production():
    backend = FakeIngestBackend()
    q = IngestQueue(backend)
    assert q.retry_delay == 2.0
    q.retry_delay = 0.0
    assert q.retry_delay == 0.0


# ── status / counts / retention ──────────────────────────────────────────────


def test_status_by_source_ref_and_by_job_id_agree():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text=_text(3), chunks_est=3)
    by_ref = q.status(source_ref="wiki:a.md")
    by_id = q.status(job_id=out["job_id"])
    assert by_ref == by_id
    assert by_ref["id"] == out["job_id"]
    assert by_ref["source_ref"] == "wiki:a.md"
    assert by_ref["state"] == "queued"
    assert by_ref["chunks_total"] == 3
    assert by_ref["chunks_done"] == 0
    assert by_ref["progress"] == 0.0
    assert by_ref["error"] is None
    assert by_ref["created_at"] == by_ref["updated_at"]
    assert set(by_ref) == (set(INGEST_JOB_FIELDS) - {"text"}) | {"progress"}


def test_status_never_leaks_the_text_blob():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    q.enqueue("wiki:a.md", text="secret line", chunks_est=1)
    assert "text" not in q.status(source_ref="wiki:a.md")


def test_status_requires_exactly_one_lookup_key():
    q = _queue(auto_start=False)
    with pytest.raises(ValueError, match="exactly ONE of job_id/source_ref"):
        q.status()
    with pytest.raises(ValueError, match="exactly ONE of job_id/source_ref"):
        q.status(job_id=1, source_ref="wiki:a.md")


def test_status_unknown_source_or_job_is_none():
    q = _queue(auto_start=False)
    assert q.status(source_ref="wiki:missing.md") is None
    assert q.status(job_id=999) is None


def test_module_level_ingest_status_reads_the_same_store():
    backend = FakeIngestBackend()
    out = _queue(backend, auto_start=False).enqueue("wiki:a.md", text="x", chunks_est=1)
    assert ingest_status(backend, source_ref="wiki:a.md")["id"] == out["job_id"]
    assert ingest_status(backend, job_id=out["job_id"])["source_ref"] == "wiki:a.md"


def test_progress_tracks_committed_batches():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    out = q.enqueue("wiki:a.md", text=_text(3), chunks_est=3)
    backend.queue_store().execute(
        "UPDATE ingest_jobs SET chunks_done = 1, chunks_total = 4 WHERE id = ?",
        (out["job_id"],),
    )
    backend.queue_store().commit()
    assert q.status(job_id=out["job_id"])["progress"] == 0.25


def test_counts_ignore_done_rows_and_empty_queue_is_empty_dict():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    assert q.counts() == {}
    _plant_job(backend, ref="wiki:q1.md", state="queued", text="x")
    _plant_job(backend, ref="wiki:q2.md", state="failed", text=None, error="boom")
    _plant_job(backend, ref="wiki:d.md", state="done", text=None)
    assert q.counts() == {"queued": 1, "failed": 1}


def test_counts_is_empty_when_the_store_is_gone():
    class NoStore(FakeIngestBackend):
        def queue_store(self):
            return None

    assert _queue(NoStore(), auto_start=False).counts() == {}


def test_cleanup_deletes_old_terminal_rows_and_keeps_live_ones():
    backend = FakeIngestBackend()
    old = _stamp_ago(DEFAULT_RETENTION_S + 3600)
    _plant_job(backend, ref="wiki:old-done.md", state="done", text=None, updated=old)
    _plant_job(backend, ref="wiki:old-failed.md", state="failed", text=None, error="x",
               updated=old)
    _plant_job(backend, ref="wiki:fresh-done.md", state="done", text=None)
    _plant_job(backend, ref="wiki:old-queued.md", state="queued", text="x", updated=old)
    _plant_job(backend, ref="wiki:old-running.md", state="running", text="x", updated=old)
    q = _queue(backend, auto_start=False)
    assert q.cleanup() == {"deleted": 2}
    remaining = {
        row[0]
        for row in backend.queue_store().execute(
            "SELECT source_ref FROM ingest_jobs"
        ).fetchall()
    }
    assert remaining == {
        "wiki:fresh-done.md",
        "wiki:old-queued.md",
        "wiki:old-running.md",
    }


def test_cleanup_keeps_rows_with_unparseable_timestamps():
    backend = FakeIngestBackend()
    _plant_job(backend, ref="wiki:weird.md", state="done", text=None,
               updated="yesterday-ish")
    q = _queue(backend, auto_start=False)
    assert q.cleanup() == {"deleted": 0}


# ── worker thread lifecycle ──────────────────────────────────────────────────


def test_activate_requeues_abandoned_rows_and_drains_the_queue():
    backend = FakeIngestBackend()
    jid = _plant_job(backend, ref="wiki:stuck.md", state="running", text=_text(4),
                     total=4, updated=_stamp_ago(1500))
    q = _queue(backend, auto_start=True)
    try:
        report = q.activate()
        assert report["requeued"] == 1
        deadline = time.time() + 5
        while time.time() < deadline:
            if backend.job_row(jid)[0] == "done":
                break
            time.sleep(0.01)
        assert backend.job_row(jid)[0] == "done"
        assert len(backend.chunks_of("wiki:stuck.md")) == 4
        assert q.counts() == {}
    finally:
        q.shutdown()


def test_shutdown_stops_the_worker_and_is_terminal():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=False)
    q.shutdown()
    q.shutdown()
    q.start_worker()
    assert q._worker is None
    out = q.enqueue("wiki:a.md", text=_text(1), chunks_est=1)
    time.sleep(0.05)
    assert backend.job_row(out["job_id"])[0] == "queued"


def test_activate_clears_a_previous_shutdown():
    backend = FakeIngestBackend()
    q = _queue(backend, auto_start=True)
    q.shutdown()
    out = q.enqueue("wiki:a.md", text=_text(2), chunks_est=2)
    assert backend.job_row(out["job_id"])[0] == "queued"
    q.activate()
    try:
        deadline = time.time() + 5
        while time.time() < deadline:
            if backend.job_row(out["job_id"])[0] == "done":
                break
            time.sleep(0.01)
        assert backend.job_row(out["job_id"])[0] == "done"
    finally:
        q.shutdown()


# ── vec backend coupling (C1-C7 ported, real store, fake embedder) ───────────


def _chunked_text(n, tag="SATZ"):
    return " ".join("%s %04d: %s." % (tag, i, "x" * 690) for i in range(n))


def _vec_backend(tmp_path, *, cfg=None, batch=32, embed=None, sid="T53"):
    backend = VecBackend(embedder=embed or _EmbedLog())
    conf = {"vec_backfill_batch": str(batch), "vec_ingest_roots": str(tmp_path)}
    conf.update(cfg or {})
    backend.initialize(
        session_id=sid,
        hermes_home=str(tmp_path / "hermes-home"),
        provider_config=conf,
    )
    backend._queue.retry_delay = 0.0
    return backend


def _vec_chunks(backend, ref):
    return backend._store.execute(
        "SELECT chunk_idx, content FROM vecchunks WHERE source_ref = ? ORDER BY chunk_idx",
        (ref,),
    ).fetchall()


def _vec_job_row(backend, jid):
    return backend._store.execute(
        "SELECT state, chunks_done, chunks_total, error FROM ingest_jobs WHERE id = ?",
        (jid,),
    ).fetchone()


def _wait_job(backend, jid, states, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = _vec_job_row(backend, jid)
        if row and row[0] in states:
            return row
        time.sleep(0.01)
    raise AssertionError(
        "job %s did not reach %s in time (last: %r)"
        % (jid, states, _vec_job_row(backend, jid))
    )


@pytest.fixture()
def vec_async(tmp_path):
    created = []

    def factory(*, cfg=None, batch=32, embed=None, sid="T53"):
        backend = _vec_backend(tmp_path, cfg=cfg, batch=batch, embed=embed, sid=sid)
        created.append(backend)
        return backend

    yield factory
    for backend in created:
        backend.shutdown()


def test_c1_flag_off_is_fully_synchronous_and_writes_no_queue_rows(vec_async):
    embed = _EmbedLog()
    backend = vec_async(embed=embed)  # no vec_ingest_async key
    out = backend.add_source("wiki:off.md", text=_chunked_text(70))
    assert out["status"] == "ingested"
    assert out["chunks_total"] == 70 and out["chunks_done"] == 70
    assert [len(w) for w in embed.calls] == [32, 32, 6]
    assert backend._store.execute(
        "SELECT COUNT(*) FROM ingest_jobs"
    ).fetchone()[0] == 0


def test_c4_threshold_64_stays_sync_65_queues(vec_async):
    embed = _EmbedLog()
    backend = vec_async(cfg={"vec_ingest_async": "true"}, embed=embed)
    out64 = backend.add_source("wiki:small.md", text=_chunked_text(64))
    assert out64["status"] == "ingested" and out64["chunks_total"] == 64
    assert backend._store.execute(
        "SELECT COUNT(*) FROM ingest_jobs"
    ).fetchone()[0] == 0
    assert backend._store.execute(
        "SELECT COUNT(*) FROM idx_meta WHERE key LIKE 'src_progress:%'"
    ).fetchone()[0] == 0
    out65 = backend.add_source("wiki:big.md", text=_chunked_text(65, "GROSS"))
    assert out65["status"] == "queued"
    assert out65["chunks_est"] == 65 and out65["chunks_total"] == 65
    assert out65["chunks_done"] == 0 and out65["queue_len"] == 1
    assert out65["source_ref"] == "wiki:big.md"
    _wait_job(backend, out65["job_id"], ("done",))
    assert len(_vec_chunks(backend, "wiki:big.md")) == 65


def test_c3_enqueue_worker_completes_and_the_source_is_searchable(vec_async):
    embed = _EmbedLog()
    backend = vec_async(cfg={"vec_ingest_async": "true"}, batch=32, embed=embed)
    ref = "wiki:async.md"
    text = _chunked_text(100)
    out = backend.add_source(ref, text=text)
    assert out["status"] == "queued" and out["chunks_est"] == 100
    _wait_job(backend, out["job_id"], ("done",))
    rows = _vec_chunks(backend, ref)
    assert [r[0] for r in rows] == list(range(100))
    hash_row = backend._store.execute(
        "SELECT value FROM idx_meta WHERE key = ?", ("src_hash:" + ref,)
    ).fetchone()
    assert hash_row and hash_row[0] == hashlib.sha256(text.encode("utf-8")).hexdigest()
    assert backend._store.execute(
        "SELECT COUNT(*) FROM idx_meta WHERE key = ?", ("src_progress:" + ref,)
    ).fetchone()[0] == 0
    job = backend._store.execute(
        "SELECT state, text, chunks_done, chunks_total FROM ingest_jobs WHERE id = ?",
        (out["job_id"],),
    ).fetchone()
    assert job == ("done", None, 100, 100)
    hits = backend.search("SATZ async queue", "vec", 5)
    assert hits and hits[0]["source_ref"] == ref
    chunk_id = backend._store.execute(
        "SELECT id FROM vecchunks WHERE source_ref = ? ORDER BY chunk_idx LIMIT 1", (ref,)
    ).fetchone()[0]
    backend.touch([chunk_id])
    assert backend._store.execute("SELECT COUNT(*) FROM chunk_heat").fetchone()[0] >= 1


def test_path_ingest_queues_and_applies_the_sidecar_header(vec_async, tmp_path):
    backend = vec_async(cfg={"vec_ingest_async": "true"})
    doc = tmp_path / "quelle.md"
    doc.write_text(_chunked_text(70, "PFAD"), encoding="utf-8")
    (tmp_path / "quelle-kontext.md").write_text(
        "# Ostermann-Urteil\n\n**Verfahren.** LG Berlin 30 O 1/26.\n", encoding="utf-8"
    )
    out = backend.add_source("wiki:quelle.md", path=str(doc))
    assert out["status"] == "queued" and out["chunks_est"] == 70
    _wait_job(backend, out["job_id"], ("done",))
    rows = _vec_chunks(backend, "wiki:quelle.md")
    assert len(rows) == 70
    assert all(content.startswith("[") for _i, content in rows)
    assert "Ostermann" in rows[0][1]


def test_c5_failed_attempt_resumes_at_the_committed_batch_boundary(vec_async):
    embed = _EmbedLog(fail_calls={2})
    backend = vec_async(cfg={"vec_ingest_async": "true"}, batch=32, embed=embed)
    ref, text = "wiki:resume.md", _chunked_text(65)
    out = backend.add_source(ref, text=text)
    assert out["status"] == "queued"
    _wait_job(backend, out["job_id"], ("done",))
    assert len(_vec_chunks(backend, ref)) == 65
    assert len(embed.calls) == 4
    joined = " ".join(embed.calls[2])
    assert "SATZ 0032" in joined and "SATZ 0000" not in joined
    assert _vec_job_row(backend, out["job_id"])[0] == "done"


def test_c5_changed_manifest_with_same_total_restarts_and_leaves_no_duplicates(
    vec_async, tmp_path
):
    doc = tmp_path / "quelle.md"
    doc.write_text(_chunked_text(65, "ALFA"), encoding="utf-8")
    embed = _EmbedLog(fail_calls={2})
    backend = vec_async(cfg={"vec_ingest_async": "true"}, batch=32, embed=embed)
    backend._queue.claim_fn = lambda: None  # park the background worker
    ref = "wiki:changed.md"
    out = backend.add_source(ref, path=str(doc))
    assert out["status"] == "queued"
    backend._queue.process_job(backend._queue.claim_next())
    row = _vec_job_row(backend, out["job_id"])
    assert row[0] == "queued" and row[1] == 32 and row[2] == 65
    assert len(_vec_chunks(backend, ref)) == 32

    doc.write_text(_chunked_text(65, "BETA"), encoding="utf-8")  # same total
    with backend._lock:
        backend._store.execute(
            "UPDATE ingest_jobs SET text = NULL WHERE id = ?", (out["job_id"],)
        )
        backend._store.commit()
    backend._queue.process_job(backend._queue.claim_next())
    row = _vec_job_row(backend, out["job_id"])
    assert row[0] == "done" and row[1] == 65 and row[2] == 65
    rows = _vec_chunks(backend, ref)
    assert [i for i, _ in rows] == list(range(65))
    assert all("BETA" in content for _i, content in rows)
    assert len(embed.calls) == 5  # [0..31], fail [32..63]; restart [0..31], [32..63], [64]


def test_c5_three_attempts_then_terminal_failed(vec_async):
    embed = _EmbedLog(fail_all=True)
    backend = vec_async(cfg={"vec_ingest_async": "true"}, embed=embed)
    out = backend.add_source("wiki:doomed.md", text=_chunked_text(65))
    assert out["status"] == "queued"
    row = _wait_job(backend, out["job_id"], ("failed",))
    assert row[3].startswith("failed after 3 attempts")
    assert row[1] == 0 and row[2] == 65
    assert _vec_chunks(backend, "wiki:doomed.md") == []
    assert len(embed.calls) == 3
    assert backend._queue.counts() == {"failed": 1}


def test_c5_stuck_running_requeues_at_initialize(tmp_path):
    embed = _EmbedLog()
    backend = _vec_backend(tmp_path, cfg={"vec_ingest_async": "true"}, embed=embed, sid="A")
    try:
        stuck = _chunked_text(70, "STUCK")
        with backend._lock:
            backend._store.execute(
                "INSERT INTO ingest_jobs(source_ref, text, chunk_chars, chunk_overlap,"
                " state, chunks_done, chunks_total, error, created_at, updated_at)"
                " VALUES('wiki:stuck.md', ?, 1200, 0, 'running', 0, 70, NULL, ?, ?)",
                (stuck, _stamp_ago(1500), _stamp_ago(1500)),
            )
            backend._store.commit()
    finally:
        backend.shutdown()
    backend2 = _vec_backend(tmp_path, cfg={"vec_ingest_async": "true"}, embed=embed, sid="B")
    try:
        jid = backend2._store.execute("SELECT id FROM ingest_jobs").fetchone()[0]
        row = _wait_job(backend2, jid, ("done",))
        assert row[1] == 70
        assert len(_vec_chunks(backend2, "wiki:stuck.md")) == 70
        assert backend2._queue.counts() == {}
    finally:
        backend2.shutdown()


def test_c5_cycle_sweep_never_stomps_a_live_job(tmp_path):
    backend = _vec_backend(tmp_path, cfg={"vec_ingest_async": "true"})
    try:
        fresh = _stamp_ago(30)
        with backend._lock:
            backend._store.execute(
                "INSERT INTO ingest_jobs(source_ref, path, text, chunk_chars,"
                " chunk_overlap, state, chunks_done, chunks_total, error, created_at,"
                " updated_at) VALUES('wiki:live.md', NULL, 'x', 1200, 0, 'running',"
                " 32, 65, NULL, ?, ?)",
                (fresh, fresh),
            )
            backend._store.commit()
        assert backend._queue.requeue_stuck_running(worker_live=True) == 0
        with backend._lock:
            backend._store.execute(
                "UPDATE ingest_jobs SET updated_at = ? WHERE source_ref = 'wiki:live.md'",
                (_stamp_ago(1200),),
            )
            backend._store.commit()
        assert backend._queue.requeue_stuck_running(worker_live=True) == 1
        assert backend._store.execute(
            "SELECT state FROM ingest_jobs WHERE source_ref = 'wiki:live.md'"
        ).fetchone()[0] == "queued"
    finally:
        backend.shutdown()


def test_c7_reingest_while_queued_replaces_the_row(vec_async):
    backend = vec_async(cfg={"vec_ingest_async": "true"})
    backend._queue.claim_fn = lambda: None  # park the claim gate
    first = backend.add_source("wiki:replace.md", text=_chunked_text(65, "ALFA"))
    assert first["status"] == "queued" and first["queue_len"] == 1
    second = backend.add_source("wiki:replace.md", text=_chunked_text(80, "BETA"))
    assert second["status"] == "queued"
    assert second["job_id"] != first["job_id"]
    assert second["queue_len"] == 1
    assert backend._store.execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE source_ref = 'wiki:replace.md'"
    ).fetchone()[0] == 1
    assert backend._store.execute(
        "SELECT chunks_total FROM ingest_jobs WHERE id = ?", (second["job_id"],)
    ).fetchone()[0] == 80
    backend._queue.claim_fn = None
    backend._queue.start_worker()
    _wait_job(backend, second["job_id"], ("done",))
    rows = _vec_chunks(backend, "wiki:replace.md")
    assert len(rows) == 80
    blob = " ".join(content for _i, content in rows)
    assert "BETA" in blob and "ALFA" not in blob


def test_reingest_while_running_answers_running_with_the_live_job_id(vec_async):
    backend = vec_async(cfg={"vec_ingest_async": "true"})
    backend._queue.claim_fn = lambda: None
    first = backend.add_source("wiki:busy.md", text=_chunked_text(65, "ALFA"))
    claimed = backend._queue.claim_next()
    assert claimed["id"] == first["job_id"]
    second = backend.add_source("wiki:busy.md", text=_chunked_text(70, "BETA"))
    assert second["status"] == "running"
    assert second["job_id"] == first["job_id"]
    assert backend._store.execute(
        "SELECT state FROM ingest_jobs WHERE id = ?", (first["job_id"],)
    ).fetchone()[0] == "running"
    backend._queue.process_job(claimed)  # the live job finishes its own source
    assert backend._store.execute(
        "SELECT state FROM ingest_jobs WHERE id = ?", (first["job_id"],)
    ).fetchone()[0] == "done"
    assert len(_vec_chunks(backend, "wiki:busy.md")) == 65


def test_reingest_after_done_replaces_the_chunks(vec_async):
    backend = vec_async(cfg={"vec_ingest_async": "true"})
    first = backend.add_source("wiki:again.md", text=_chunked_text(65, "ALFA"))
    _wait_job(backend, first["job_id"], ("done",))
    assert len(_vec_chunks(backend, "wiki:again.md")) == 65
    second = backend.add_source("wiki:again.md", text=_chunked_text(70, "BETA"))
    assert second["status"] == "queued" and second["job_id"] != first["job_id"]
    _wait_job(backend, second["job_id"], ("done",))
    rows = _vec_chunks(backend, "wiki:again.md")
    assert len(rows) == 70
    blob = " ".join(content for _i, content in rows)
    assert "BETA" in blob and "ALFA" not in blob


def test_vec_ingest_status_reports_the_queue_state(vec_async):
    backend = vec_async(cfg={"vec_ingest_async": "true"})
    backend._queue.claim_fn = lambda: None
    out = backend.add_source("wiki:status.md", text=_chunked_text(65))
    st = backend.ingest_status("wiki:status.md")
    assert st["source_ref"] == "wiki:status.md"
    assert st["status"] == "queued" and st["state"] == "queued"
    assert st["job_id"] == out["job_id"]
    assert st["chunks_total"] == 65 and st["chunks_done"] == 0
    assert "text" not in st
    backend._queue.claim_fn = None
    backend._queue.start_worker()
    _wait_job(backend, out["job_id"], ("done",))
    done = backend.ingest_status("wiki:status.md")
    assert done["status"] == "ingested" and done["state"] == "done"
    assert done["chunks_total"] == 65
    assert backend.ingest_status("wiki:never.md") is None


def test_async_flag_off_never_touches_the_queue_even_above_the_threshold(vec_async):
    embed = _EmbedLog()
    backend = vec_async(embed=embed)  # flag off
    out = backend.add_source("wiki:sync.md", text=_chunked_text(70))
    assert out["status"] == "ingested" and out["chunks_total"] == 70
    assert backend._store.execute(
        "SELECT COUNT(*) FROM ingest_jobs"
    ).fetchone()[0] == 0
    assert backend.ingest_status("wiki:sync.md")["status"] == "ingested"


def test_vec_new_store_always_carries_the_ingest_jobs_table(tmp_path):
    backend = _vec_backend(tmp_path)
    try:
        cols = [
            row[1]
            for row in backend._store.execute("PRAGMA table_info(ingest_jobs)").fetchall()
        ]
        assert cols == _LEGACY_COLUMNS
    finally:
        backend.shutdown()
