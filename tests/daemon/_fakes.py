"""tests/daemon/_fakes.py — shared fakes for the daemon tests."""

import hashlib
import pathlib
import sqlite3
import threading

from memrack_core.ltm.ingest import ensure_schema


class FakeIngestBackend:
    """In-memory ingest-capable backend exposing the public coupling surface."""

    def __init__(self, *, ready=True, batch=32):
        self.name = "fake"
        self._conn = sqlite3.connect(":memory:", check_same_thread=False)
        self._conn.execute(
            "CREATE TABLE chunks (source_ref TEXT NOT NULL, chunk_idx INTEGER NOT NULL,"
            " content TEXT NOT NULL, PRIMARY KEY(source_ref, chunk_idx))"
        )
        self._conn.execute("CREATE TABLE idx_meta (key TEXT PRIMARY KEY, value TEXT)")
        self._conn.commit()
        ensure_schema(self._conn)
        self._lock = threading.RLock()
        self._ready = ready
        self._batch = batch
        self.finalized = []
        self.reads = []
        self.embed_calls = []

    def add_source(self, *args, **kwargs):  # capability marker
        raise NotImplementedError

    def queue_store(self):
        return self._conn

    def store_lock(self):
        return self._lock

    def ingest_ready(self):
        return self._ready

    def embed_batch_size(self):
        return self._batch

    def embed_batch(self, texts):
        self.embed_calls.append(list(texts))
        return [[float(len(t) % 7) / 7, 0.5, 0.25] for t in texts]

    def read_source(self, path, pages=None):
        self.reads.append(str(path))
        return pathlib.Path(path).read_text(encoding="utf-8")

    def prepare_chunks(
        self, text, *, chunk_chars=1200, chunk_overlap=0, path=None, source_ref=None
    ):
        return [line for line in str(text).split("\n") if line.strip()]

    def write_source_batch(self, conn, source_ref, chunks, vectors, start):
        replaced = 0
        if start == 0:
            replaced = conn.execute(
                "SELECT COUNT(*) FROM chunks WHERE source_ref = ?", (source_ref,)
            ).fetchone()[0]
            conn.execute("DELETE FROM chunks WHERE source_ref = ?", (source_ref,))
        for offset, (chunk, _vec) in enumerate(
            zip(chunks[start:start + len(vectors)], vectors)
        ):
            conn.execute(
                "INSERT OR REPLACE INTO chunks(source_ref, chunk_idx, content)"
                " VALUES(?, ?, ?)",
                (source_ref, start + offset, chunk),
            )
        return replaced

    def finalize_source(self, conn, source_ref, text):
        conn.execute(
            "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
            ("src_hash:" + source_ref, hashlib.sha256(text.encode("utf-8")).hexdigest()),
        )
        self.finalized.append(source_ref)

    # test helpers
    def chunks_of(self, source_ref):
        return self._conn.execute(
            "SELECT chunk_idx, content FROM chunks WHERE source_ref = ? ORDER BY chunk_idx",
            (source_ref,),
        ).fetchall()

    def age_job_row(self, job_id, stamp="2000-01-01T00:00:00.000000Z"):
        with self._lock:
            self._conn.execute(
                "UPDATE ingest_jobs SET updated_at = ? WHERE id = ?", (stamp, job_id)
            )
            self._conn.commit()
