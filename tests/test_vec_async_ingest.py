"""T-053 — the async ingest queue (contracts C1–C7, unit seam: fake embedder).

Default-OFF law (C1): without ``vec_ingest_async`` every ingest behaves
exactly as before — synchronous, no queue rows, no worker. Flag ON (C2/C3/C4):
sources above the 64-chunk sync threshold enter ``ingest_jobs`` and a lazy
daemon worker embeds BATCH-wise with per-batch checkpoints in idx_meta
(``src_progress:<ref>``); resume continues at the committed batch boundary
(C5: 3 attempts then terminal failed; abandoned running rows requeue at init).
These tests exercise the STORE laws, never the embedder (fake _embed, no
network — sqlite_vec is only needed for the embeddings virtual table).
"""
import importlib.util
import json
import pathlib
import sqlite3
import sys
import threading
import time

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
spec = importlib.util.spec_from_file_location("memrack", _ROOT / "__init__.py")
mr = importlib.util.module_from_spec(spec)
spec.loader.exec_module(mr)
sys.modules["memrack"] = mr
import memrack as mr  # noqa: E402

try:
    import sqlite_vec          # noqa: F401
    SQLITE_VEC = True
except ImportError:
    SQLITE_VEC = False

pytestmark = pytest.mark.skipif(not SQLITE_VEC,
                                reason="the async queue tests run the REAL store "
                                       "(facts_vec2) — needs the optional sqlite-vec dep")


# ── seams ────────────────────────────────────────────────────────────────────

def _vec_mod():
    vecspec = importlib.util.spec_from_file_location(
        "memrack_backends_vec", pathlib.Path(_ROOT / "backends" / "vec.py"))
    VEC = importlib.util.module_from_spec(vecspec)
    vecspec.loader.exec_module(VEC)
    return VEC


class _EmbedLog:
    """Fake embedder: deterministic dim-4 vectors + a per-call window log.
    ``fail_calls`` = 1-based embed-call numbers that raise exactly once;
    ``fail_all`` = every call raises. The initialize-time DIMENSION PROBE is
    answered silently (never logged, never counted) — the call log stays
    ingest-only."""

    def __init__(self, fail_calls=None, fail_all=False, dim=4):
        self.calls = []
        self.fail_calls = set(fail_calls or ())
        self.fail_all = fail_all
        self.dim = dim

    def __call__(self, texts, timeout=300):
        if list(texts) == ["memrack dimension probe"]:
            return [[0.1, 0.2, 0.3, 0.4]]
        self.calls.append(list(texts))
        if self.fail_all or len(self.calls) in self.fail_calls:
            raise RuntimeError("embedder down (fake)")
        return [[float(len(t)) % 7 / 7, 0.5, 0.25] + [0.0] * (self.dim - 3)
                for t in texts]


def _backend(tmp_path, monkeypatch, cfg=None, batch=32, embed=None, sid="T53"):
    """A VecBackend with the probe forced on and a fake embedder — the store
    laws are tested, never the embedder (the embedder is the live proof)."""
    VEC = _vec_mod()
    vb = VEC.VecBackend()
    monkeypatch.setattr(vb, "_probe", lambda: True)
    emb = embed or _EmbedLog()
    monkeypatch.setattr(vb, "_embed", emb)
    conf = {"vec_backfill_batch": str(batch), "vec_ingest_roots": str(tmp_path)}
    conf.update(cfg or {})
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hermes-home"))
    # R1 law (review r1): the worker reads the BOUND hermes_home — bind the
    # store to the SAME dir the env var advertises, so the sandbox doc
    # (tmp_path/quelle.md) stays OUTSIDE the secret wall as in production.
    vb.initialize(session_id=sid, hermes_home=str(tmp_path / "hermes-home"), provider_config=conf)
    vb._retry_delay = 0.0     # tests never wait out the retry backoff
    return vb, emb, VEC


def _chunked_text(n, tag="SATZ"):
    """Text of exactly n chunks at chunk_chars=1200: n ~700-char sentences
    (any two joined exceed the window, one alone fits)."""
    return " ".join("%s %04d: %s." % (tag, i, "x" * 690) for i in range(n))


def _stamp_ago(seconds):
    t = time.time() - seconds
    return (time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(t))
            + "%06dZ" % (t % 1 * 1e6))


def _job_row(vb, jid):
    return vb._store.execute(
        "SELECT state, chunks_done, chunks_total, error FROM ingest_jobs"
        " WHERE id = ?", (jid,)).fetchone()


def _wait_job(vb, jid, states, timeout=15.0):
    deadline = time.time() + timeout
    while time.time() < deadline:
        row = _job_row(vb, jid)
        if row and row[0] in states:
            return row
        time.sleep(0.01)
    raise AssertionError("job %s did not reach %s in time (last: %r)"
                         % (jid, states, _job_row(vb, jid)))


def _chunks_of(vb, ref):
    return vb._store.execute(
        "SELECT chunk_idx, content FROM vecchunks WHERE source_ref = ?"
        " ORDER BY chunk_idx", (ref,)).fetchall()


# ── C1: default OFF — byte-identical sync ingest, zero queue rows ───────────

def test_flag_off_stays_fully_synchronous(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch)   # no vec_ingest_async key
    out = vb.add_source("wiki:off.md", text=_chunked_text(70))
    assert out["status"] == "ingested" and out["chunks"] == 70, out
    assert [len(w) for w in emb.calls] == [32, 32, 6]     # one inline embed run
    assert vb._store.execute("SELECT COUNT(*) FROM ingest_jobs").fetchone()[0] == 0


# ── C4: threshold boundary 64/65 + the exact queued shape ───────────────────

def test_threshold_64_stays_sync_65_queues(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"})
    out64 = vb.add_source("wiki:small.md", text=_chunked_text(64))
    assert out64["status"] == "ingested" and out64["chunks"] == 64, out64
    assert vb._store.execute("SELECT COUNT(*) FROM ingest_jobs").fetchone()[0] == 0
    assert vb._store.execute(
        "SELECT COUNT(*) FROM idx_meta WHERE key LIKE 'src_progress:%'"
    ).fetchone()[0] == 0                                    # the sync path never checkpoints
    out65 = vb.add_source("wiki:big.md", text=_chunked_text(65, "GROSS"))
    assert set(out65) == {"status", "source_ref", "job_id", "chunks_est", "queue_len"}, out65
    assert out65["status"] == "queued" and out65["chunks_est"] == 65
    assert out65["queue_len"] == 1 and out65["source_ref"] == "wiki:big.md"
    _wait_job(vb, out65["job_id"], ("done",))
    assert len(_chunks_of(vb, "wiki:big.md")) == 65


# ── C3/C2: worker completes with checkpoints, dedupe/heat laws intact ───────

def test_enqueue_worker_completes_and_searchable(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"},
                            batch=32)
    ref = "wiki:async.md"
    text = _chunked_text(100)
    out = vb.add_source(ref, text=text)
    assert out["status"] == "queued" and out["chunks_est"] == 100, out
    _wait_job(vb, out["job_id"], ("done",))
    rows = _chunks_of(vb, ref)
    assert [r[0] for r in rows] == list(range(100))          # chunk_idx 0..99
    hash_row = vb._store.execute(
        "SELECT value FROM idx_meta WHERE key = ?", ("src_hash:" + ref,)).fetchone()
    assert hash_row and hash_row[0] == VEC._sha256(text)      # dedupe hash lands at completion
    assert vb._store.execute(                                # checkpoint deleted on completion
        "SELECT COUNT(*) FROM idx_meta WHERE key = ?",
        ("src_progress:" + ref,)).fetchone()[0] == 0
    job = vb._store.execute(
        "SELECT state, text, chunks_done, chunks_total FROM ingest_jobs WHERE id = ?",
        (out["job_id"],)).fetchone()
    assert job == ("done", None, 100, 100)                   # row kept, text blob dropped
    hits = vb.search("SATZ async queue", "vec", 5)
    assert hits and hits[0]["source_ref"] == ref, hits
    vb.touch([rows[0][0], rows[5][0]])                       # own heat counter still works
    heats = vb._store.execute("SELECT COUNT(*) FROM chunk_heat").fetchone()[0]
    assert heats >= 1


def test_path_ingest_queues_with_sidecar_header(tmp_path, monkeypatch):
    # the host read-denylist (agent.file_safety) lazy-imports vendored
    # runtime modules — same hermes-tree insertion as test_vec_ingest_containment
    _hermes = pathlib.Path.home() / ".hermes" / "hermes-agent"
    if _hermes.is_dir() and str(_hermes) not in sys.path:
        sys.path.insert(0, str(_hermes))
    pytest.importorskip("agent.file_safety",
                        reason="host read-denylist needs the Hermes tree")
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"})
    doc = tmp_path / "quelle.md"
    doc.write_text(_chunked_text(70, "PFAD"), encoding="utf-8")
    (tmp_path / "quelle-kontext.md").write_text(
        "# Ostermann-Urteil\n\n**Verfahren.** LG Berlin 30 O 1/26.\n", encoding="utf-8")
    out = vb.add_source("wiki:quelle.md", path=str(doc))
    assert out["status"] == "queued" and out["chunks_est"] == 70, out
    _wait_job(vb, out["job_id"], ("done",))
    rows = _chunks_of(vb, "wiki:quelle.md")
    assert len(rows) == 70
    assert all(c.startswith("[") for _i, c in rows), rows[0][1][:80]  # T-051 header parity
    assert "Ostermann" in rows[0][1]


# ── C5: failed attempt → resume AT the committed batch boundary ─────────────

def test_failed_attempt_resumes_at_batch_boundary(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"},
                            batch=32, embed=_EmbedLog(fail_calls={2}))
    ref, text = "wiki:resume.md", _chunked_text(65)
    out = vb.add_source(ref, text=text)
    assert out["status"] == "queued", out
    _wait_job(vb, out["job_id"], ("done",))
    assert len(_chunks_of(vb, ref)) == 65
    assert len(emb.calls) == 4, len(emb.calls)          # a1:[32] +fail +a2:[32,1]
    joined = " ".join(emb.calls[2])                     # attempt 2's first window
    assert "SATZ 0032" in joined and "SATZ 0000" not in joined, joined[:120]
    assert _job_row(vb, out["job_id"])[0] == "done"


def test_three_attempts_then_terminal_failed(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"},
                            embed=_EmbedLog(fail_all=True))
    out = vb.add_source("wiki:doomed.md", text=_chunked_text(65))
    assert out["status"] == "queued", out
    row = _wait_job(vb, out["job_id"], ("failed",))
    assert row[3].startswith("failed after 3 attempts"), row
    assert row[1] == 0 and row[2] == 65
    assert len(_chunks_of(vb, "wiki:doomed.md")) == 0       # nothing half-landed
    assert len(emb.calls) == 3                              # exactly the 3 attempts
    assert vb.queue_counts() == {"failed": 1}


# ── C5: stuck 'running' (dead worker) requeues at initialize ────────────────

def test_stuck_running_requeues_at_initialize(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"})
    stuck = _chunked_text(70, "STUCK")
    with vb._lock:
        vb._store.execute(
            "INSERT INTO ingest_jobs(source_ref, text, chunk_chars, chunk_overlap,"
            " state, chunks_done, chunks_total, error, created_at, updated_at)"
            " VALUES('wiki:stuck.md', ?, 1200, 0, 'running', 0, 70, NULL, ?, ?)",
            (stuck, _stamp_ago(1500), _stamp_ago(1500)))     # abandoned 25 min ago
        vb._store.commit()
    vb2, emb2, VEC2 = _backend(tmp_path, monkeypatch,
                               cfg={"vec_ingest_async": "true"}, sid="T53b")
    jid = vb2._store.execute("SELECT id FROM ingest_jobs").fetchone()[0]
    row = _wait_job(vb2, jid, ("done",))
    assert row[1] == 70
    assert len(_chunks_of(vb2, "wiki:stuck.md")) == 70
    assert vb2.queue_counts() == {}                          # done rows never count


# ── C5: the cycle sweep never stomps a live worker's fresh running row ──────

def test_cycle_sweep_never_stomps_a_live_job(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"})
    stop = threading.Event()
    t = threading.Thread(target=stop.wait, args=(10,))
    t.start()
    vb._worker = t                        # the cycle view: THIS instance's worker lives
    fresh = _stamp_ago(30)
    with vb._lock:
        vb._store.execute(
            "INSERT INTO ingest_jobs(source_ref, path, text, chunk_chars,"
            " chunk_overlap, state, chunks_done, chunks_total, error,"
            " created_at, updated_at)"
            " VALUES('wiki:live.md', NULL, 'x', 1200, 0, 'running', 32, 65,"
            " NULL, ?, ?)", (fresh, fresh))
        vb._store.commit()
    assert vb._requeue_stuck_running() == 0        # live worker + fresh stamp
    stale = _stamp_ago(1200)                       # 20 min untouched: abandoned
    with vb._lock:
        vb._store.execute(
            "UPDATE ingest_jobs SET updated_at = ? WHERE source_ref = 'wiki:live.md'",
            (stale,))
        vb._store.commit()
    assert vb._requeue_stuck_running() == 1
    assert vb._store.execute(
        "SELECT state FROM ingest_jobs WHERE source_ref = 'wiki:live.md'"
    ).fetchone()[0] == "queued"
    stop.set()
    t.join()


# ── C7: RE-ingest of the same ref while queued REPLACES the row ─────────────

def test_reingest_while_queued_replaces_row(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch, cfg={"vec_ingest_async": "true"})
    # park the claim gate (NOT _vec_ok — that is add_source's own gate): the
    # worker spawns and exits on every enqueue, the rows stay queued.
    monkeypatch.setattr(vb, "_claim_next_queued", lambda: None)
    first = vb.add_source("wiki:replace.md", text=_chunked_text(65, "ALFA"))
    assert first["status"] == "queued" and first["queue_len"] == 1, first
    second = vb.add_source("wiki:replace.md", text=_chunked_text(80, "BETA"))
    assert second["status"] == "queued"
    assert second["job_id"] != first["job_id"]
    assert second["queue_len"] == 1                          # replaced, not duplicated
    assert vb._store.execute(
        "SELECT COUNT(*) FROM ingest_jobs WHERE source_ref = 'wiki:replace.md'"
    ).fetchone()[0] == 1
    assert vb._store.execute(
        "SELECT chunks_total FROM ingest_jobs WHERE id = ?",
        (second["job_id"],)).fetchone()[0] == 80
    del vb._claim_next_queued       # restore the real claim (instance attr off)
    vb._start_worker()
    _wait_job(vb, second["job_id"], ("done",))
    rows = _chunks_of(vb, "wiki:replace.md")
    assert len(rows) == 80
    blob = " ".join(c for _i, c in rows)
    assert "BETA" in blob and "ALFA" not in blob             # the new content wins


# ── C2: the schema migration 2 → 3 is idempotent ────────────────────────────

def test_schema_bump_2_to_3_idempotent(tmp_path, monkeypatch):
    vb, emb, VEC = _backend(tmp_path, monkeypatch)
    with vb._lock:
        vb._store.execute(
            "UPDATE idx_meta SET value='2' WHERE key='schema_version'")
        vb._store.commit()
    vb2, emb2, VEC2 = _backend(tmp_path, monkeypatch, sid="T53c")
    for store in (vb2._store,):
        ver = store.execute(
            "SELECT value FROM idx_meta WHERE key='schema_version'").fetchone()[0]
        assert ver == "3", ver
        assert store.execute(
            "SELECT 1 FROM sqlite_master WHERE name='ingest_jobs'").fetchone()


# ── C6: the memrack_status surface (hermetic: the provider's vec probe and
# dimension embed are faked at the urllib seam — no ollama contact) ───────────

def _fake_urlopen_tags(monkeypatch):
    """Fake the embedder HTTP surface for the PROVIDER-loaded vec copy (the
    one-copy law: instance patches on OUR module copy stay invisible to the
    provider's own spec-load — so the urllib seam is the unit seam here)."""
    import io
    import urllib.error

    def handler(req, timeout=None):
        url = getattr(req, "full_url", str(req))
        body = {"models": [{"name": "nomic-embed-text"}]}
        if "/api/embed" in url or "/embeddings" in url:
            body = {"embeddings": [[0.1, 0.2, 0.3, 0.4]]}
        class R:
            def read(self):
                return json.dumps(body).encode()
            def __enter__(self):
                return self
            def __exit__(self, *a):
                return False
        return R()

    monkeypatch.setattr("urllib.request.urlopen", handler)


def _provider(tmp_path, monkeypatch):
    _fake_urlopen_tags(monkeypatch)
    prov = mr._MemrackBase(config={"vec_in_rack": "true"})
    prov.initialize(session_id="Q53", hermes_home=str(tmp_path))
    return prov


def _plant_jobs(tmp_path, rows):
    db = sqlite3.connect(str(tmp_path / "plugin-data" / "memrack" / "vec-index.db"))
    try:
        for ref, state, err in rows:
            db.execute(
                "INSERT INTO ingest_jobs(source_ref, path, text, chunk_chars,"
                " chunk_overlap, state, chunks_done, chunks_total, error,"
                " created_at, updated_at)"
                " VALUES(?, NULL, 'x', 1200, 0, ?, 0, 5, ?, ?, ?)",
                (ref, state, err, _stamp_ago(0), _stamp_ago(0)))
        db.commit()
    finally:
        db.close()


def test_status_carries_vec_queue_counts(tmp_path, monkeypatch):
    prov = _provider(tmp_path, monkeypatch)
    assert prov._rack.get("vec") is not None, "vec must rack on vec_in_rack"
    _plant_jobs(tmp_path, [("wiki:q1.md", "queued", None),
                           ("wiki:q2.md", "failed", "boom"),
                           ("wiki:q3.md", "done", None)])
    st = prov.status()
    assert st["vec_queue"] == {"queued": 1, "failed": 1}, st.get("vec_queue")


def test_status_omits_vec_queue_when_empty(tmp_path, monkeypatch):
    prov = _provider(tmp_path, monkeypatch)
    st = prov.status()
    assert "vec_queue" not in st, st.get("vec_queue")
