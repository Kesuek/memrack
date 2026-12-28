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


class RecordingClient:
    """Duck-typed MemoryClient: records every call, answers canned data.

    `rack` is the injected rack (a real `memrack_core.ltm.rack.Rack` or a
    duck-typed snapshot carrier); without one the client has no tool mirror.
    """

    mode = "embedded"
    url = None

    def __init__(self, *, rack=None, status=None, search_answer=None, write_answer=None):
        self.calls = []
        self._rack = rack
        self._status = status or {
            "mode": "embedded",
            "url": None,
            "ok": True,
            "error": None,
            "error_kind": None,
            "rack": {"backends": [], "cards": {}, "counts": {}},
            "telemetry": {"schema": 1, "counters": {}, "gauges": {}, "timers": {}},
            "load_errors": [],
        }
        self._search_answer = search_answer
        self._write_answer = write_answer

    @property
    def rack(self):
        return self._rack

    def search(self, req, **kw):
        self.calls.append(("search", req, kw))
        if self._search_answer is not None:
            return dict(self._search_answer)
        return {
            "query": req.query,
            "results": [
                {"content": "the relay listens on port 9000", "backend": "fake"}
            ],
            "error": None,
        }

    def write(self, kind, content, **kw):
        self.calls.append(("write", kind, content, kw))
        if self._write_answer is not None:
            return dict(self._write_answer)
        return {"status": "stored", "target": "fake:1"}

    def get(self, target, **kw):
        self.calls.append(("get", target, kw))
        return None

    def status(self):
        self.calls.append(("status",))
        return dict(self._status)

    def close(self):
        return None


class MirrorBackend:
    """Duck-typed docked provider backend: mirrored schemas + dispatch."""

    def __init__(self, name="demo", *, schemas=None, answer=None, error=None):
        self.name = name
        self.best_for = ""
        self.limits = ""
        self.built_in = False
        self.search_modes = ()
        self.calls = []
        self._schemas = list(schemas or [])
        self._answer = answer
        self._error = error

    def tool_schemas(self):
        return [dict(schema) for schema in self._schemas]

    def handle_tool_call(self, name, args=None, **kwargs):
        self.calls.append((name, dict(args or {}), dict(kwargs)))
        if self._error is not None:
            raise self._error
        if self._answer is not None:
            return dict(self._answer)
        return {"tool": name, "args": dict(args or {})}


class PlainRackBackend:
    """A rack member that carries no tool surface at all."""

    name = "plain"
    best_for = ""
    limits = ""
    built_in = True
    search_modes = ()


MIRROR_PARAMS = {
    "type": "object",
    "properties": {"q": {"type": "string"}},
    "required": ["q"],
    "additionalProperties": False,
}


def function_schema(name, description="", params=None):
    """A provider tool schema in the function-wrapped OpenAI shape."""
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": params
            or {"type": "object", "properties": {}, "required": []},
        },
    }


def flat_schema(name, description="", params=None):
    """A provider tool schema in the flat MCP-ish shape."""
    return {
        "name": name,
        "description": description,
        "inputSchema": params or {"type": "object", "properties": {}},
    }
