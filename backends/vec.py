"""Built-in "vec" backend: an AUTONOMOUS DOCUMENT STORE (opt-in).

Autonomy law (T-047, 2026-11-09): the vec store carries its OWN corpus as
chunks — it is no longer an index over the base-db ledger. The automatic
ledger harvest is ENDED; the fact ledger plays no role in search anymore
(no attach in the read path, no auto-embedding of base-db facts).

Store schema (``plugin-data/memrack/vec-index.db``):
  - ``vecchunks``  (id PK, source_ref, chunk_idx, content, hash, ts)
                   UNIQUE(source_ref, chunk_idx)
  - ``facts_vec2`` (vec0 embeddings; rowid = chunk id)
  - ``chunk_heat`` (chunk_id PK, heat) — the OWN per-chunk heat counter
  - ``idx_meta``   model/dimension/schema_version/legacy_imported/src_hash:*
One-time migration: legacy facts_vec2 harvest rows (rowid = ledger fact id)
become first-class chunks with ``source_ref = ledger:facts:<id>`` via a
READ-ONLY-attach read of the ledger — the canonical ledger is never mutated.

Ingest: ``add_source`` (the ``memrack_vec_add`` tool / ``hermes memrack vec
add`` CLI): text or path → mechanical chunks (sentence boundaries when
possible, otherwise a hard split) → batched embeds → upsert. Re-ingest of a
source_ref REPLACES (old chunks of the ref out, new in). No LLM calls; the
embeddings are the only model contact. PDFs need the OPTIONAL dep pypdf —
fail loud with an install hint when it is missing, and fail loud when a pdf
extraction yields no text.

Async ingest (T-053, opt-in via ``vec_ingest_async``): sources above the
64-chunk sync threshold (C4) enter the ``ingest_jobs`` queue in this store
(schema_version 3) and a lazy daemon worker per backend instance embeds
batch-wise, committing row + checkpoint (idx_meta ``src_progress:<ref>`` =
{"done","total","job"}) per batch — a death mid-source loses at most the
open batch, a resume re-embeds from the committed boundary (C2/C5: 3
attempts, then terminal failed; abandoned running rows requeue at
initialize). Default OFF: without the flag every path is byte-identical to
the synchronous ingest.

Membership: off by default (``vec_in_rack`` toggle); when disabled the rack
has zero Ollama contact and zero cold start.
"""

import calendar
import hashlib
import json
import logging
import os
import re
import sqlite3
import threading
import time
from pathlib import Path

_LOG = logging.getLogger("memrack.backends.vec")

PLUGIN_NAME = "vec"

_EMBED_MODEL = "nomic-embed-text"
_OLLAMA_HOST = "http://127.0.0.1:11434"

_SCHEMA_VERSION = "3"   # T-053: + ingest_jobs (the async ingest queue), idempotent bump

_SYNC_CHUNK_LIMIT = 64      # T-053 C4: chunks_est <= 64 stays synchronous (also flag on)
_STALE_RUNNING_S = 15 * 60  # T-053 C5: a 'running' row untouched for 15 min is abandoned
_MAX_ATTEMPTS = 3           # T-053 C5: 3 attempts, then terminal failed

_SENTENCE = re.compile(r"[^.!?\n]*[.!?…]+[\"')\]]?\s*")

_PDF_HINT = ("pdf ingest needs the optional dep pypdf — install it with "
             "'pip install pypdf' (declared in plugin.yaml pip_dependencies)")


def _sidecar_context(path, source_ref, max_chars=280):
    """Chunk-level context prefix (T-051, 2026-11-29): every chunk gets a tiny
    identity line so chunk-level semantic recall does not depend on the chunk
    carrying the institution/identifier itself (proven gap on redacted court
    documents and Az-only queries). Source of truth: a sibling
    `<stem>-kontext.md` sidecar — first `#` heading (else frontmatter title)
    plus the first key line (**Verfahren.**/**Dokument.**/**Parteien.**).
    Returns "" when no sidecar exists or anything fails — fail-soft, an
    ingest must never break on sidecar metadata (no LLM calls)."""
    try:
        p = Path(str(path)).expanduser().resolve()
        sidecar = p.parent / (p.stem + "-kontext.md")
        if not sidecar.is_file():
            return ""
        raw = sidecar.read_text(encoding="utf-8", errors="replace")[:8000]
    except Exception:
        return ""
    title, heading, key = "", "", ""
    m = re.search(r"^title:\s*(.+)$", raw, re.M)
    if m:
        title = m.group(1).strip().strip("\"'")[:120]
    m = re.search(r"^#\s+(.+)$", raw, re.M)
    if m:
        heading = m.group(1).strip()[:140]
    base = heading or title
    for pat in ("**Verfahren.**", "**Dokument.**", "**Parteien.**",
                "**Auftrag und These.**"):
        idx = raw.find(pat)
        if idx >= 0:
            key = raw[idx + len(pat):].split("\n", 1)[0].strip()[:120]
            break
    out = (" — ".join([x for x in (base, key) if x])).strip()
    return out[:max_chars]


def _utcnow_iso():
    """UTC-Z with microseconds — the cross-store chronology law."""
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime()) + "%06dZ" % (time.time() % 1 * 1e6)


def _cfg_truthy(value):
    """The store/writer law for toggles: bool or "true"/"false" strings."""
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in ("true", "yes", "on", "1")


def _job_age_seconds(ts):
    """Seconds since one of our UTC-Z stamps; None when unparseable (a
    foreign-format row is never called stale by the 15-min sweep — only the
    initialize recovery, which runs with no living worker, requeues then).
    The house format glues the six micro digits to the seconds (no dot)."""
    s = str(ts).strip().rstrip("Z")
    if len(s) > 19 and s[-6:].isdigit():
        s = s[:19] + "." + s[-6:]          # glued micros → dotted form
    for fmt in ("%Y-%m-%dT%H:%M:%S.%f", "%Y-%m-%dT%H:%M:%S"):
        try:
            return max(0.0, time.time() - calendar.timegm(time.strptime(s, fmt)))
        except ValueError:
            continue
    return None


def _sha256(text):
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def chunk_text(text, chunk_chars=1200, chunk_overlap=0):
    """Mechanical chunking: sentence boundaries when possible, a hard split
    when a single sentence exceeds the window — NO LLM calls."""
    size = max(50, min(int(chunk_chars), 8000))
    ov = max(0, min(int(chunk_overlap), size // 2))
    chunks = []
    buf = ""
    raw = text
    sentences = []
    pos = 0
    while pos < len(raw):
        m = _SENTENCE.match(raw, pos)
        if m and m.end() < len(raw):
            sentences.append(raw[pos:m.end()])
            pos = m.end()
        else:
            sentences.append(raw[pos:])
            pos = len(raw)
    for s in sentences:
        s = s.strip()
        if not s:
            continue
        while len(s) > size:   # hard split of an over-long sentence
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(s[:size])
            s = s[size:]
        cand = (buf + " " + s).strip() if buf else s
        if len(cand) <= size:
            buf = cand
        else:
            if buf:
                chunks.append(buf)
            buf = s
    if buf:
        chunks.append(buf)
    if ov and len(chunks) > 1:
        carried = []
        for i, c in enumerate(chunks):
            if i == 0:
                carried.append(c)
            else:
                tail = chunks[i - 1][-ov:]
                carried.append((tail + " " + c).strip())
        chunks = carried
    return chunks


class VecBackend:
    """Autonomous document store over a local embedding model (sqlite-vec)."""

    name = PLUGIN_NAME
    best_for = ("autonomous document corpus: ingest .md/.txt/pdf into chunks and "
                "recall them semantically via a local embedding model (sqlite-vec); "
                "opt-in — the floor stays table-only for ms-fast fts")
    limits = ("an INDEPENDENT corpus — ONLY what was ingested here is in (no automatic "
              "ledger harvest); pdf ingest needs the optional pypdf dep; requires a "
              "reachable embedder (local Ollama by default, or any OpenAI-compatible "
              "endpoint via embedding_endpoint/embedding_base_url) AND its membership "
              "toggle; cold start on the first query after a restart lives here")
    search_modes = ("vec",)
    writeable = False   # no atomic facts: ingest goes through add_source/vec add

    def __init__(self):
        self._store: sqlite3.Connection | None = None
        self._store_path: Path | None = None
        self._lock = threading.Lock()
        self._worker_start_lock = threading.Lock()   # R2 (review r1): worker-Start ist TOCTOU-geschützt
        self._provider_config: dict = {}
        self._hermes_home: Path | None = None   # R1 (review r1): C3 — der Worker liest den Home NUR hier, nie os.environ
        self._model = _EMBED_MODEL
        self._host = _OLLAMA_HOST
        self._vec_ok = False
        self._vec_gap = "not initialized"
        self._batch = 8   # embed batch: CPU-SSE4.2-Backend reality (2026-11-29):
        # batch32 → ~7 min/request und jeder Timeout frisst den Ingest; 8 bleibt
        # unter allen Client-Timeouts (Live-Befund Session 28./29.11.)
        self._ledger_path: Path | None = None
        # T-053 (async ingest queue): flag default OFF (C1) — no worker, no
        # queue entry, byte-identical ingest while off.
        self._async_enabled = False
        self._worker: threading.Thread | None = None
        self._worker_stop = threading.Event()
        self._job_attempts: dict = {}
        self._retry_delay = 2.0   # seconds between C5 attempts (linear backoff, capped)

    # ── lifecycle ──
    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        self._provider_config = dict(provider_config or {})
        self._hermes_home = Path(hermes_home).resolve() if hermes_home else None
        self._model = self._provider_config.get("embedding_model") or self._model
        self._host = self._provider_config.get("ollama_host") or self._host
        try:
            self._batch = max(1, int(self._provider_config.get("vec_backfill_batch") or 8))
        except (TypeError, ValueError):
            self._batch = 8
        # T-053 C1: the async ingest flag — default OFF, no env var, no new
        # config surface beyond this key.
        self._async_enabled = _cfg_truthy(self._provider_config.get("vec_ingest_async"))
        base = Path(hermes_home or (Path.home() / ".hermes")) / "plugin-data" / "memrack"
        base.mkdir(parents=True, exist_ok=True)
        import urllib.parse
        self._ledger_path = base / "memrack.db"
        self._store_path = base / "vec-index.db"
        self._store = sqlite3.connect(
            "file:" + urllib.parse.quote(str(self._store_path), safe="/") + "?mode=rwc",
            check_same_thread=False, timeout=5.0, uri=True)
        self._vec_ok = False
        self._vec_gap = "embedder not probed yet"
        self._upgrade_store()   # vecchunks/chunk_heat/version — embedder-independent
        if not self._probe():
            self._log_state()
            return  # honest degrade: store stays open, modes stay empty until the embedder shows up
        try:
            import sqlite_vec
            self._store.enable_load_extension(True)
            sqlite_vec.load(self._store)
            self._store.enable_load_extension(False)
            dim = self._dimension()
            self._adopt_dim(dim)
            self._store.commit()
            self._vec_ok = bool(dim) and "mismatch" not in self._vec_gap
            if self._vec_ok:
                self._migrate_legacy()
        except (sqlite3.OperationalError, AttributeError) as exc:
            self._vec_ok = False
            self._vec_gap = "extension/store setup failed: %s" % exc
            _LOG.warning("vec backend degraded: %s", exc)
        self._log_state()
        if self._async_enabled:
            # T-053 C5/C3: recover abandoned jobs, then wake the lazy worker
            # (it parks itself when the embedder is down — jobs wait queued).
            self._worker_stop.clear()
            requeued = self._requeue_stuck_running()
            if requeued:
                _LOG.info("vec async: %d abandoned running job(s) requeued", requeued)
            self._start_worker()

    def _log_state(self):
        if self._vec_ok:
            _LOG.info("vec backend ready (%s, store %s)", self._model, self._store_path)
        else:
            _LOG.warning("vec backend unavailable: %s", self._vec_gap)

    # ── store upgrade (T-047): vecchunks + chunk_heat + version marker ──
    # T-053 (C2): schema_version 3 adds the ``ingest_jobs`` queue table —
    # idempotent (fresh stores are born at the current version, older ones
    # bump exactly once); the migration is embedder-independent and runs on
    # every initialize regardless of the flag (the table costs one row set).
    def _upgrade_store(self):
        with self._lock:
            self._store.executescript(
                "CREATE TABLE IF NOT EXISTS vecchunks ("
                "  id INTEGER PRIMARY KEY,"
                "  source_ref TEXT NOT NULL,"
                "  chunk_idx INTEGER NOT NULL,"
                "  content TEXT NOT NULL,"
                "  hash TEXT NOT NULL,"
                "  ts TEXT NOT NULL,"
                "  UNIQUE(source_ref, chunk_idx));"
                "CREATE TABLE IF NOT EXISTS chunk_heat ("
                "  chunk_id INTEGER PRIMARY KEY,"
                "  heat INTEGER NOT NULL DEFAULT 0);"
                "CREATE TABLE IF NOT EXISTS idx_meta ("
                "  key TEXT PRIMARY KEY, value TEXT);"
                "CREATE TABLE IF NOT EXISTS ingest_jobs ("
                "  id INTEGER PRIMARY KEY,"
                "  source_ref TEXT NOT NULL UNIQUE,"
                "  path TEXT,"
                "  text TEXT,"
                "  chunk_chars INTEGER, chunk_overlap INTEGER,"
                "  state TEXT NOT NULL CHECK (state IN"
                "    ('queued','running','done','failed')),"
                "  chunks_done INTEGER DEFAULT 0, chunks_total INTEGER DEFAULT 0,"
                "  error TEXT, created_at TEXT, updated_at TEXT);")
            row = self._store.execute(
                "SELECT value FROM idx_meta WHERE key='schema_version'").fetchone()
            if row is None:
                self._store.execute(
                    "INSERT INTO idx_meta(key, value) VALUES('schema_version', ?)",
                    (_SCHEMA_VERSION,))
                self._store.execute(
                    "INSERT INTO idx_meta(key, value) VALUES('version_law', ?)",
                    ("t047-vec-autonomous",))
            elif str(row[0]) != _SCHEMA_VERSION:
                self._store.execute(
                    "UPDATE idx_meta SET value = ? WHERE key = 'schema_version'",
                    (_SCHEMA_VERSION,))
            self._store.commit()

    # ── embedder probe / embedding ──
    # NO hard wiring: the embedder resolves from the memrack provider config
    # (vec group). Default = local Ollama exactly as before. `openai` style
    # points at ANY OpenAI-compatible embeddings endpoint — paste the base_url
    # of a provider already configured in Hermes (Nous Portal inference API,
    # ollama-cloud via a custom provider, a self-hosted llama.cpp /v1) and set
    # `embedding_api_key_env` to the SAME env var the provider profile expects.
    # Keys resolve through the secret scope ONLY (multiplex law: a refused
    # scope never falls through to os.environ — PR #154152 round-3); the env
    # read survives only when no Hermes tree is alongside (standalone runs).
    # Dimension changes = empty the vec store (
    # idx_meta carries model + dim, no live re-index).
    def _resolve_embedder(self):
        style = (self._provider_config.get("embedding_endpoint") or "ollama")
        style = str(style).strip().lower()
        if style not in ("ollama", "openai"):
            style = "ollama"
        base = str(self._provider_config.get("embedding_base_url") or "").strip().rstrip("/")
        key_env = str(self._provider_config.get("embedding_api_key_env") or "").strip()
        return style, base, key_env

    def _api_key(self, key_env):
        if not key_env:
            return ""
        try:
            from agent.secret_scope import get_secret
        except ImportError:
            return os.environ.get(key_env, "")   # no Hermes tree: standalone runs only
        try:
            return str(get_secret(key_env) or "")
        except Exception:
            # Scope refused (e.g. UnscopedSecretError on a multiplexed gateway
            # — core raises it ON PURPOSE so a plugin cannot read another
            # profile's key from the shared process env). NEVER read
            # os.environ around that wall: return "" and report the gap
            # (PR #154152 round-3).
            return ""

    def _probe(self):
        try:
            import sqlite_vec  # noqa: F401
        except ImportError:
            self._vec_gap = "sqlite-vec package not installed (optional dep)"
            return False
        style, base, key_env = self._resolve_embedder()
        if style == "openai":
            return self._probe_openai(base, key_env)
        try:
            import urllib.request
            with urllib.request.urlopen(self._host.rstrip("/") + "/api/tags", timeout=1) as resp:
                tags = json.load(resp)
        except Exception as exc:
            self._vec_gap = "%s not reachable: %s" % (self._host, exc)
            return False
        names = [str(m.get("name", "")).split(":")[0] for m in tags.get("models", [])]
        if self._model not in names:
            self._vec_gap = "embedding model %r not pulled (ollama list)" % self._model
            return False
        self._vec_gap = ""
        return True

    def _probe_openai(self, base, key_env):
        """Ready = the endpoint answers /models (the model itself is NOT gated:
        provider model lists paginate/vary, the first embed call fails loud
        with the honest error if the id is wrong)."""
        if not base:
            self._vec_gap = ("openai embedder selected but embedding_base_url "
                             "not set (e.g. the provider profile's inference url)")
            return False
        import urllib.error
        import urllib.request
        headers = {"Content-Type": "application/json"}
        key = self._api_key(key_env)
        if key_env and not key:
            self._vec_gap = ("embedding key %r unavailable (secret scope "
                             "refused or env unset) — no Authorization "
                             "header sent" % key_env)
            return False
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            req = urllib.request.Request(base + "/models", headers=headers)
            with urllib.request.urlopen(req, timeout=10) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            self._vec_gap = "%s/models answered HTTP %s (check embedding_api_key_env " \
                            "%r / the provider token)" % (base, exc.code, key_env)
            return False
        except Exception as exc:
            self._vec_gap = "%s not reachable: %s" % (base, exc)
            return False
        self._vec_gap = ""
        return True


    def _embed(self, texts, timeout=300):
        import urllib.request
        style, base, key_env = self._resolve_embedder()
        body = json.dumps({"model": self._model, "input": list(texts)}).encode("utf-8")
        if style == "openai":
            headers = {"Content-Type": "application/json"}
            key = self._api_key(key_env)
            if key:
                headers["Authorization"] = "Bearer " + key
            req = urllib.request.Request(base + "/embeddings", data=body, headers=headers)
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                data = json.load(resp)
            out = []
            for item in (data.get("data") or []):
                emb = item.get("embedding")
                if emb is None:
                    raise RuntimeError("embedding endpoint returned no embedding vector")
                out.append([float(x) for x in emb])
            return out
        req = urllib.request.Request(self._host.rstrip("/") + "/api/embed", data=body,
                                     headers={"Content-Type": "application/json"})
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            data = json.load(resp)
        return list(data.get("embeddings") or [])

    def _dimension(self):
        try:
            vecs = self._embed(["memrack dimension probe"])
        except Exception as exc:
            self._vec_gap = "dimension probe failed: %s: %s" % (type(exc).__name__, exc)
            return None
        if not vecs or not vecs[0]:
            self._vec_gap = "dimension probe returned no embedding"
            return None
        return len(vecs[0])

    def _adopt_dim(self, dim):
        assert self._store is not None
        if dim is None:
            self._vec_ok = False
            return
        exists = self._store.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts_vec2'").fetchone()
        if exists is None:
            self._store.executescript(
                "CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec2 USING vec0(embedding float[%d]);"
                % dim)
            return
        row = self._store.execute("SELECT vec_length(embedding) FROM facts_vec2 LIMIT 1").fetchone()
        if row and row[0] is not None and int(row[0]) != dim:
            self._vec_ok = False
            self._vec_gap = ("vec dimension mismatch: index expects %s, model %r produces %d"
                             % (row[0], self._model, dim))
            _LOG.warning("vec backend degraded: %s", self._vec_gap)

    # ── legacy migration: the ONE read-only-attach this backend still does ──
    def _migrate_legacy(self):
        """Convert legacy facts_vec2 harvest rows (rowid = ledger fact id) into
        first-class chunks; rows whose ledger fact is gone are dropped (honest
        count). Runs ONCE per store; the harvest itself is ENDED."""
        assert self._store is not None
        done = self._store.execute(
            "SELECT value FROM idx_meta WHERE key='chunks_migrated'").fetchone()
        if done:
            return
        try:
            rows = self._store.execute(
                "SELECT v.rowid FROM facts_vec2 v"
                " LEFT JOIN vecchunks c ON c.id = v.rowid WHERE c.id IS NULL").fetchall()
        except sqlite3.OperationalError:
            rows = []
        if not rows:
            with self._lock:
                self._store.execute(
                    "INSERT INTO idx_meta(key, value) VALUES('chunks_migrated', 'none-needed')")
                self._store.commit()
            return
        migrated = dropped = 0
        for (rid,) in rows:
            with self._lock:
                exists = self._store.execute(
                    "SELECT 1 FROM vecchunks WHERE id = ?", (rid,)).fetchone()
            if exists:
                continue
            content = target = ts = None
            attached = self._ledger()
            try:
                if attached is not None:
                    row = self._store.execute(
                        "SELECT content, target, ts FROM ledger.facts f"
                        " WHERE f.id = ?", (rid,)).fetchone()
                    if row:
                        content, target, ts = row
            finally:
                self._detach()
            if content is None:
                with self._lock:
                    self._store.execute("DELETE FROM facts_vec2 WHERE rowid = ?", (rid,))
                    self._store.commit()
                dropped += 1
                continue
            if ts is None:
                ts = _utcnow_iso()
            source_ref = "ledger:facts:%d" % rid
            with self._lock:
                self._store.execute(
                    "INSERT OR REPLACE INTO vecchunks(id, source_ref, chunk_idx, content,"
                    " hash, ts) VALUES(?, ?, 0, ?, ?, ?)",
                    (rid, source_ref, content, _sha256(content), ts))
                self._store.commit()
            migrated += 1
        with self._lock:
            self._store.execute(
                "INSERT INTO idx_meta(key, value) VALUES('chunks_migrated', ?)",
                ("migrated=%d,dropped=%d" % (migrated, dropped),))
            self._store.commit()
        _LOG.info("vec backend: legacy harvest rows converted to chunks (%d migrated, %d dropped)",
                  migrated, dropped)

    def _ledger(self):
        assert self._store is not None
        if not self._ledger_path or not self._ledger_path.exists():
            return None
        self._store.execute("ATTACH DATABASE 'file:%s?mode=ro' AS ledger" % self._ledger_path)
        return True

    def _detach(self):
        try:
            self._store.execute("DETACH DATABASE ledger")
        except sqlite3.OperationalError:
            pass

    # ── ingest: the autonomous path (replace-by-ref, hash dedupe) ──
    def add_source(self, source_ref, text=None, path=None, chunk_chars=1200,
                   chunk_overlap=0, pages=None):
        """Ingest one source: read/extract → chunk → embed-batched → upsert.
        RE-ingest of a source_ref REPLACES (old chunks of the ref out). No LLM
        calls; the embeddings are the only model contact. Fail loud."""
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError("source_ref required (a stable reading reference, "
                             "e.g. a wiki path or a file path)")
        source_ref = source_ref.strip()
        if (text is None) == (path is None):
            raise ValueError("exactly ONE of text/path is required")
        if not self._vec_ok:
            raise RuntimeError("vec store not ready: %s" % self._vec_gap)
        if path is not None:
            text = self._read_source(path, pages)
        assert self._store is not None
        import sqlite_vec
        text = str(text or "")
        if not text.strip():
            return {"status": "empty", "source_ref": source_ref, "chunks": 0}
        full_hash = _sha256(text)
        prior = self._store.execute(
            "SELECT value FROM idx_meta WHERE key = ?",
            ("src_hash:" + source_ref,)).fetchone()
        have = self._store.execute(
            "SELECT COUNT(*) FROM vecchunks WHERE source_ref = ?", (source_ref,)).fetchone()[0]
        if prior and prior[0] == full_hash and have:
            return {"status": "deduped", "deduped": True, "source_ref": source_ref,
                    "chunks": have}
        chunks = chunk_text(text, chunk_chars=chunk_chars or 1200,
                            chunk_overlap=chunk_overlap or 0)
        if not chunks:
            return {"status": "empty", "source_ref": source_ref, "chunks": 0}
        # T-053 C4: with the async flag on, sources above the sync threshold
        # enter the ingest queue instead of racing the call timeout — the
        # worker embeds batch-wise with checkpoints. Small docs stay sync
        # (no tempo loss, also flag on); deduped refs never queue.
        if self._async_enabled and len(chunks) > _SYNC_CHUNK_LIMIT:
            return self._enqueue_job(source_ref, text, path,
                                     chunk_chars, chunk_overlap, len(chunks))
        if path is not None:
            header = _sidecar_context(path, source_ref)
            if header:
                # T-051: the header rides on EVERY chunk (chunk-level context
                # prefix); slightly exceeds chunk_chars — acceptable against
                # the embedder's 8k-token window.
                chunks = ["[%s] %s" % (header, c) for c in chunks]
        vecs = []
        for start in range(0, len(chunks), self._batch):
            window = chunks[start:start + self._batch]
            got = self._embed(window)
            if len(got) != len(window):
                raise RuntimeError("embedding count mismatch: %d != %d"
                                   % (len(got), len(window)))
            vecs.extend(got)
        ts = _utcnow_iso()
        old_ids = [r[0] for r in self._store.execute(
            "SELECT id FROM vecchunks WHERE source_ref = ?", (source_ref,)).fetchall()]
        with self._lock:
            next_id = self._store.execute(
                "SELECT COALESCE(MAX(id), 0) FROM vecchunks").fetchone()[0] + 1
            self._store.execute("DELETE FROM vecchunks WHERE source_ref = ?", (source_ref,))
            if old_ids:
                self._store.executemany("DELETE FROM chunk_heat WHERE chunk_id = ?",
                                        [(i,) for i in old_ids])
                self._store.execute(
                    "DELETE FROM facts_vec2 WHERE rowid NOT IN (SELECT id FROM vecchunks)")
            for i, (chunk, vec) in enumerate(zip(chunks, vecs)):
                cid = next_id + i
                self._store.execute(
                    "INSERT INTO vecchunks(id, source_ref, chunk_idx, content, hash, ts)"
                    " VALUES(?, ?, ?, ?, ?, ?)",
                    (cid, source_ref, i, chunk, _sha256(chunk), ts))
                self._store.execute(
                    "INSERT OR REPLACE INTO facts_vec2(rowid, embedding) VALUES(?, ?)",
                    (cid, sqlite_vec.serialize_float32(vec)))
            self._store.execute(
                "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
                ("src_hash:" + source_ref, full_hash))
            self._store.commit()
        return {"status": "ingested", "source_ref": source_ref,
                "chunks": len(chunks), "replaced": len(old_ids)}

    # ── T-053: the async ingest queue (C2/C3/C4/C5) ──
    # The tool call RETURNS after taking the job; a lazy daemon worker per
    # backend instance embeds batch-wise and commits row + checkpoint in ONE
    # transaction per batch (idx_meta ``src_progress:<ref>`` =
    # {"done","total","job"}) — a death mid-source loses at most the open
    # batch, a resume re-embeds from the committed boundary. The worker
    # operates strictly on the store initialize() bound to THIS home (the
    # connection it touches IS self._store — no env lookups, no unbound
    # reads; HX002/HX012 law). DB access follows the house lock discipline:
    # short critical sections under self._lock, never held across an embed.
    def _start_worker(self):
        """C3: lazy daemon worker, ONE per backend instance; respawns on the
        next enqueue/recovery whenever it has exited (queue drained or the
        embedder-gap park)."""
        if self._worker_stop.is_set():
            return
        # R2 (review r1): TOCTOU guard — two concurrent add_source calls must
        # not both see is_alive()==False and start two workers.
        with self._worker_start_lock:
            if self._worker is not None and self._worker.is_alive():
                return
            self._worker = threading.Thread(target=self._worker_loop,
                                            name="memrack-vec-ingest", daemon=True)
            self._worker.start()

    def _worker_loop(self):
        while not self._worker_stop.is_set():
            self._requeue_stuck_running()          # C5: sweep before every cycle
            job = self._claim_next_queued()
            if job is None:
                return   # queue drained (or embedder gap) — respawn on demand
            try:
                self._process_job(job)
            except Exception as exc:               # one job must never kill the worker
                _LOG.warning("vec async: job %s crashed out of band: %s: %s",
                             job.get("id"), type(exc).__name__, exc)
                self._attempt_fail(job, "worker crash: %s: %s"
                                    % (type(exc).__name__, exc))

    def _requeue_stuck_running(self):
        """C5 recovery: 'running' rows without a living worker go back to
        'queued'. At initialize (no worker of this instance alive yet) every
        running row is abandoned by construction — one worker per home, a
        cross-process double-run is not a v1 target. Inside a worker cycle
        only rows untouched for 15 min are swept (the embed timeout is 5 min;
        a live job refreshes updated_at per batch) — a live job is never
        stomped."""
        if self._store is None:
            return 0
        worker_live = self._worker is not None and self._worker.is_alive()
        with self._lock:
            rows = self._store.execute(
                "SELECT id, updated_at FROM ingest_jobs WHERE state = 'running'"
            ).fetchall()
            ids = []
            for jid, updated_at in rows:
                age = _job_age_seconds(updated_at)
                if not worker_live or (age is not None and age > _STALE_RUNNING_S):
                    ids.append(jid)
            if not ids:
                return 0
            self._store.executemany(
                "UPDATE ingest_jobs SET state = 'queued', updated_at = ?"
                " WHERE id = ? AND state = 'running'",
                [(_utcnow_iso(), jid) for jid in ids])
            self._store.commit()
            return len(ids)

    def _claim_next_queued(self):
        """Oldest queued row → state 'running' (atomic under the lock). the
        claim gate is _vec_ok: no ready embedder, no attempts burned — jobs
        wait honestly queued until the next ready initialize."""
        if self._store is None or not self._vec_ok:
            return None
        with self._lock:
            row = self._store.execute(
                "SELECT id, source_ref, path, text, chunk_chars, chunk_overlap,"
                " COALESCE(chunks_done, 0) FROM ingest_jobs"
                " WHERE state = 'queued' ORDER BY id LIMIT 1").fetchone()
            if row is None:
                return None
            cur = self._store.execute(
                "UPDATE ingest_jobs SET state = 'running', updated_at = ?"
                " WHERE id = ? AND state = 'queued'", (_utcnow_iso(), row[0]))
            # R3 (review r1): re-check the state INSIDE the UPDATE — a second
            # process could claim between SELECT and UPDATE; rowcount 0 ⇒ lose
            # the round honestly instead of double-processing.
            if cur.rowcount != 1:
                self._store.commit()
                return None
            self._store.commit()
            return {"id": row[0], "source_ref": row[1], "path": row[2],
                    "text": row[3], "chunk_chars": row[4],
                    "chunk_overlap": row[5], "chunks_done": row[6]}

    def _enqueue_job(self, source_ref, text, path, chunk_chars, chunk_overlap,
                     chunks_est):
        """C4: take the job, answer queued AT ONCE —
        {"status": "queued", "source_ref", "job_id", "chunks_est", "queue_len"}.
        Re-ingest of the same source_ref REPLACES the row (no duplicates).
        The text rides as the enqueue-time snapshot — the containment-checked
        read the queue decision was made on: chunk boundaries, the dedupe
        hash and a pages-limited pdf extraction all stay exactly as the
        caller asked (the frozen DDL carries no pages column; a file changed
        after enqueue lands via a later normal re-add). Path stays in its own
        column; the checkpoint-carrying resume is the job-id-keyed rule in
        _checkpoint_done."""
        assert self._store is not None
        now = _utcnow_iso()
        with self._lock:
            prior = self._store.execute(
                "SELECT id, state FROM ingest_jobs WHERE source_ref = ?",
                (source_ref,)).fetchone()
            if prior and prior[1] == "running":
                # R4 (review r1): a live worker holds this row — INSERT OR
                # REPLACE would orphan its later UPDATEs silently. The caller
                # gets "running" and retries after completion; a later re-add
                # cleans the old chunks at its batch-0 as usual.
                queue_len = self._store.execute(
                    "SELECT COUNT(*) FROM ingest_jobs WHERE state = 'queued'"
                ).fetchone()[0]
                return {"status": "running", "source_ref": source_ref,
                        "job_id": prior[0], "queue_len": queue_len}
            self._store.execute(
                "INSERT OR REPLACE INTO ingest_jobs(source_ref, path, text,"
                " chunk_chars, chunk_overlap, state, chunks_done, chunks_total,"
                " error, created_at, updated_at)"
                " VALUES(?, ?, ?, ?, ?, 'queued', 0, ?, NULL, ?, ?)",
                (source_ref, str(path) if path is not None else None, text,
                 chunk_chars or 1200, chunk_overlap or 0, chunks_est, now, now))
            self._store.execute(
                "DELETE FROM idx_meta WHERE key = ?", ("src_progress:" + source_ref,))
            job_id = self._store.execute(
                "SELECT id FROM ingest_jobs WHERE source_ref = ?",
                (source_ref,)).fetchone()[0]
            queue_len = self._store.execute(
                "SELECT COUNT(*) FROM ingest_jobs WHERE state = 'queued'"
            ).fetchone()[0]
            self._store.commit()
        self._start_worker()
        _LOG.info("vec async: job %d queued for %r (%d chunks est., queue %d)",
                  job_id, source_ref, chunks_est, queue_len)
        return {"status": "queued", "source_ref": source_ref, "job_id": job_id,
                "chunks_est": chunks_est, "queue_len": queue_len}

    def _process_job(self, job):
        """Worker body: derive chunks from the job's OWN text (deterministic —
        same text + same chunk params ⇒ same boundaries), reconcile the
        checkpoint, embed batch-wise, commit per batch."""
        jid, ref = job["id"], job["source_ref"]
        try:
            text = job["text"] or ""
            if not str(text).strip() and job["path"]:
                # the row lost its text: fallback re-read (containment re-checked)
                text = self._read_source(job["path"])
            text = str(text or "")
            chunks = [] if not text.strip() else chunk_text(
                text, chunk_chars=job["chunk_chars"] or 1200,
                chunk_overlap=job["chunk_overlap"] or 0)
            if not chunks:
                self._job_finish_empty(jid, ref)
                return
            if job["path"] is not None:
                header = _sidecar_context(job["path"], ref)   # T-051 header parity
                if header:
                    chunks = ["[%s] %s" % (header, c) for c in chunks]
            total = len(chunks)
            done = self._checkpoint_done(jid, ref, total)
            with self._lock:
                self._store.execute(
                    "UPDATE ingest_jobs SET chunks_total = ?, chunks_done = ?,"
                    " updated_at = ? WHERE id = ?",
                    (total, done, _utcnow_iso(), jid))
                self._store.commit()
            import sqlite_vec   # proven importable by the claim gate
            for start in range(done, total, self._batch):
                window = chunks[start:start + self._batch]
                got = self._embed(window)   # NO lock held across the embed call
                if len(got) != len(window):
                    raise RuntimeError("embedding count mismatch: %d != %d"
                                       % (len(got), len(window)))
                self._job_commit_batch(jid, ref, chunks, got, start, total,
                                       sqlite_vec)
        except Exception as exc:
            self._attempt_fail(job, "%s: %s" % (type(exc).__name__, exc))
            return
        self._job_finalize(jid, ref, text, total)

    def _checkpoint_done(self, jid, ref, total):
        """Committed chunks from a previous attempt of THIS job (C2 resume):
        trusted only when the checkpoint names this job id AND matches the
        freshly derived chunk count — a replaced job or changed content
        renders the old boundary meaningless (fresh start; the batch-0
        replace deletes the stale partial rows)."""
        with self._lock:
            row = self._store.execute(
                "SELECT value FROM idx_meta WHERE key = ?",
                ("src_progress:" + ref,)).fetchone()
        try:
            ck = json.loads(row[0]) if row else None
        except (TypeError, ValueError):
            ck = None
        if not isinstance(ck, dict) or ck.get("job") != jid:
            return 0
        try:
            done, ck_total = int(ck.get("done") or 0), int(ck.get("total") or 0)
        except (TypeError, ValueError):
            return 0
        if ck_total != total or not (0 <= done <= total):
            return 0
        return done

    def _job_commit_batch(self, jid, ref, chunks, vecs, start, total, sqlite_vec):
        """Upsert THIS batch + advance row and checkpoint in ONE committed
        transaction (C2: already-embedded batches are never re-embedded —
        the checkpoint's done IS a committed batch boundary by construction)."""
        assert self._store is not None
        end = start + len(vecs)
        ts = _utcnow_iso()
        with self._lock:
            if start == 0:
                old_ids = [r[0] for r in self._store.execute(
                    "SELECT id FROM vecchunks WHERE source_ref = ?",
                    (ref,)).fetchall()]
                self._store.execute("DELETE FROM vecchunks WHERE source_ref = ?", (ref,))
                if old_ids:
                    self._store.executemany("DELETE FROM chunk_heat WHERE chunk_id = ?",
                                            [(i,) for i in old_ids])
                    self._store.execute(
                        "DELETE FROM facts_vec2 WHERE rowid NOT IN (SELECT id FROM vecchunks)")
            next_id = self._store.execute(
                "SELECT COALESCE(MAX(id), 0) FROM vecchunks").fetchone()[0] + 1
            for i, (chunk, vec) in enumerate(zip(chunks[start:end], vecs)):
                cid = next_id + i
                self._store.execute(
                    "INSERT OR REPLACE INTO vecchunks(id, source_ref, chunk_idx,"
                    " content, hash, ts) VALUES(?, ?, ?, ?, ?, ?)",
                    (cid, ref, start + i, chunk, _sha256(chunk), ts))
                self._store.execute(
                    "INSERT OR REPLACE INTO facts_vec2(rowid, embedding) VALUES(?, ?)",
                    (cid, sqlite_vec.serialize_float32(vec)))
            done = end
            self._store.execute(
                "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
                ("src_progress:" + ref,
                 json.dumps({"done": done, "total": total, "job": jid})))
            self._store.execute(
                "UPDATE ingest_jobs SET chunks_done = ?, chunks_total = ?,"
                " updated_at = ? WHERE id = ?", (done, total, _utcnow_iso(), jid))
            self._store.commit()

    def _job_finalize(self, jid, ref, text, total):
        """Completion: the dedupe hash lands, the checkpoint goes, the row
        turns 'done' and drops its text blob (MB-scale rows must not bloat
        the store forever; path/counters stay as the honest audit)."""
        with self._lock:
            self._store.execute(
                "DELETE FROM facts_vec2 WHERE rowid NOT IN (SELECT id FROM vecchunks)")
            self._store.execute(
                "INSERT OR REPLACE INTO idx_meta(key, value) VALUES(?, ?)",
                ("src_hash:" + ref, _sha256(text)))
            self._store.execute(
                "DELETE FROM idx_meta WHERE key = ?", ("src_progress:" + ref,))
            self._store.execute(
                "UPDATE ingest_jobs SET state = 'done', text = NULL, chunks_done = ?,"
                " chunks_total = ?, error = NULL, updated_at = ? WHERE id = ?",
                (total, total, _utcnow_iso(), jid))
            self._store.commit()
        self._job_attempts.pop(jid, None)
        _LOG.info("vec async: job %d done (%r, %d chunks)", jid, ref, total)

    def _job_finish_empty(self, jid, ref):
        """Nothing ingestable at process time (extraction emptied, file gone
        empty): terminal 'done', honestly annotated — no retry can help."""
        with self._lock:
            self._store.execute(
                "UPDATE ingest_jobs SET state = 'done', text = NULL,"
                " chunks_done = 0, chunks_total = 0,"
                " error = 'source empty at process time (nothing ingested)',"
                " updated_at = ? WHERE id = ?", (_utcnow_iso(), jid))
            self._store.commit()

    def _attempt_fail(self, job, message):
        """C5: 3 attempts, then terminal failed. An in-progress attempt goes
        back to 'queued' with the error recorded (visible truth); the
        checkpoint survives — the resume continues at the committed boundary."""
        jid = job["id"]
        n = self._job_attempts.get(jid, 0) + 1
        self._job_attempts[jid] = n
        try:
            if n >= _MAX_ATTEMPTS:
                state = "failed"
                error = "failed after %d attempts: %s" % (n, message)
            else:
                state = "queued"
                error = "attempt %d/%d failed: %s" % (n, _MAX_ATTEMPTS, message)
            with self._lock:
                self._store.execute(
                    "UPDATE ingest_jobs SET state = ?, error = ?, updated_at = ?"
                    " WHERE id = ?", (state, error[:400], _utcnow_iso(), jid))
                self._store.commit()
            if state == "queued" and self._retry_delay > 0 \
                    and not self._worker_stop.is_set():
                time.sleep(min(self._retry_delay * n, 10.0))
        except sqlite3.Error:
            _LOG.warning("vec async: attempt bookkeeping failed for job %s", jid)

    # ── T-053 C6: minimal queue visibility for the memrack_status surface ──
    def queue_counts(self):
        """Nonzero job counts by state ({queued|running|failed: n}); {} on an
        empty queue or an unavailable store — the status omits the field
        entirely then (no token bloat on the card)."""
        if self._store is None:
            return {}
        try:
            with self._lock:
                rows = self._store.execute(
                    "SELECT state, COUNT(*) FROM ingest_jobs"
                    " WHERE state IN ('queued','running','failed')"
                    " GROUP BY state").fetchall()
        except sqlite3.DatabaseError:
            return {}
        return {state: int(n) for state, n in rows if int(n)}

    # ── ingest path containment (Security-Review #154152) ──
    # A prompt-injected tool call must not ingest secrets ($HERMES_HOME/.env,
    # auth.json, ~/.ssh) into the corpus and ship them to the embedding host.
    # Rules: the path must resolve (symlinks resolved) under a CONFIGURED root
    # (vec_ingest_roots, fallback: the home dir; wiki_root rides along when
    # configured) — and the SECRET WALLS (HERMES_HOME, ~/.ssh, .env* names)
    # refuse even when a configured root happens to cover them. Walls win.
    def _ingest_roots(self):
        roots: "list[Path]" = []
        raw_conf = self._provider_config.get("vec_ingest_roots")
        if raw_conf:
            if isinstance(raw_conf, str):
                raw_conf = [x for x in raw_conf.split(",") if x.strip()]
            for raw in raw_conf:
                roots.append(Path(str(raw)).expanduser().resolve())
        wiki_root = self._provider_config.get("wiki_root")
        if wiki_root:
            roots.append(Path(str(wiki_root)).expanduser().resolve())
        return roots or [Path.home().resolve()]

    def _check_ingest_path(self, path):
        p = Path(str(path)).expanduser().resolve()
        # R1 (review r1): the initialize()-bound home is the ONLY source in the
        # worker path (C3/HX002/HX012); the env fallback survives solely for a
        # non-initialized sync-path edge, never reached by the worker.
        home = self._hermes_home or Path(
            os.environ.get("HERMES_HOME") or (Path.home() / ".hermes")).resolve()
        ssh_dir = (Path.home() / ".ssh").resolve()
        if p == home or home in p.parents:
            raise PermissionError(
                "vec ingest path refused: inside HERMES_HOME — %s" % p)
        if p == ssh_dir or ssh_dir in p.parents:
            raise PermissionError(
                "vec ingest path refused: inside ~/.ssh — %s" % p)
        if any(str(part).startswith(".env") for part in [p.name, *p.parents]):
            raise PermissionError(
                "vec ingest path refused: .env file — %s" % p)
        # Host read-denylist as a PRIMARY wall (Security-Review #154152 round 2):
        # covers the global root's auth.json / mcp-tokens/ / vault/ /
        # browser-profile/ under profiles — paths the HERMES_HOME wall above
        # misses when HERMES_HOME points at <root>/profiles/<name>. Also
        # covers /proc and /dev. Own walls stay as the fallback for
        # memrack-specific rules (roots enforcement below), but the host
        # verdict wins first.
        try:
            from agent.file_safety import (
                get_read_block_error as _read_block_error)
        except ImportError:
            _read_block_error = None  # no Hermes tree: own walls only
        if _read_block_error is not None:
            block_msg = _read_block_error(str(p))
            if block_msg:
                raise PermissionError(
                    "vec ingest path refused: %s — %s" % (block_msg, p))
        roots = self._ingest_roots()
        if not any(p == r or r in p.parents for r in roots):
            raise PermissionError(
                "vec ingest path refused: outside the configured ingest roots "
                "(set vec_ingest_roots in the memrack config to widen) — %s "
                "(allowed roots: %s)" % (p, ", ".join(str(r) for r in roots)))
        return p

    def _read_source(self, path, pages=None):
        """Containment check → .md/.txt straight to text; .pdf via pypdf
        extraction (OPTIONAL dep, fail loud with an install hint; fail loud on
        empty extraction). The containment check runs FIRST — a prompt-injected
        path never reaches the reader, no matter how valid the file looks."""
        self._check_ingest_path(path)
        p = Path(str(path))
        if not p.exists():
            raise FileNotFoundError("source path not found: %s" % p)
        suffix = p.suffix.lower()
        if suffix == ".pdf":
            try:
                import pypdf  # noqa: F401
            except ImportError:
                raise RuntimeError(_PDF_HINT)
            from pypdf import PdfReader
            reader = PdfReader(str(p))
            page_list = reader.pages
            if pages is not None:
                page_list = page_list[:max(0, int(pages))]
            parts = []
            for page in page_list:
                try:
                    parts.append(page.extract_text() or "")
                except Exception as exc:   # a single broken page must not sink the doc
                    _LOG.warning("pdf page extraction failed: %s", exc)
            text = "\n\n".join(parts).strip()
            if not text.strip():
                raise RuntimeError(
                    "pdf extraction yielded no text (%s, %d page(s) read) — "
                    "no text layer (would need OCR, which this backend never runs)"
                    % (p.name, len(page_list)))
            return text
        return p.read_text(encoding="utf-8", errors="replace")

    # ── search: knn over ALL chunk embeddings; the join comes from OWN vecchunks ──
    def card_modes(self):
        return ("vec",) if self._vec_ok else ()

    def search(self, query, mode, k):
        if not self._vec_ok:
            raise ValueError("vec not available: %s" % self._vec_gap)
        if mode != "vec":
            raise ValueError("this engine carries mode %r not (modes: %s)" % (mode, ["vec"]))
        import sqlite_vec
        assert self._store is not None
        q_vecs = self._embed([query])
        if not q_vecs:
            return []
        qvec = sqlite_vec.serialize_float32(q_vecs[0])
        rows = self._store.execute(
            "SELECT v.rowid, v.distance, c.chunk_idx, c.source_ref, c.content, c.ts,"
            " COALESCE(h.heat, 0)"
            " FROM facts_vec2 v JOIN vecchunks c ON c.id = v.rowid"
            " LEFT JOIN chunk_heat h ON h.chunk_id = v.rowid"
            " WHERE v.embedding MATCH ? AND k = ?", (qvec, k)).fetchall()
        hits = []
        for i, (cid, dist, cidx, ref, content, ts, heat) in enumerate(rows, 1):
            if content is None:
                continue
            ref_read = "vec:%s#c%d" % (ref, cidx)
            hits.append({"backend": self.name, "kind": "doc", "id": cid,
                         "chunk_id": cid, "chunk_idx": cidx, "source_ref": ref,
                         "content": content, "ref": ref_read, "target": ref_read,
                         "rank": i, "ts": ts, "hits": int(heat),
                         "distance": round(float(dist), 4)})
        return hits

    # ── heat: the OWN per-chunk counter (the ledger plays no role) ──
    def touch(self, ids):
        clean = []
        for tid in ids:
            try:
                clean.append(int(tid))
            except (TypeError, ValueError):
                continue
        if not clean or self._store is None:
            return
        with self._lock:
            for _attempt in range(5):
                try:
                    self._store.executemany(
                        "INSERT INTO chunk_heat(chunk_id, heat) VALUES(?, 1)"
                        " ON CONFLICT(chunk_id) DO UPDATE SET heat = heat + 1",
                        [(i,) for i in clean])
                    self._store.commit()
                    break
                except sqlite3.OperationalError:
                    _LOG.warning("vec touch locked (attempt %d)", _attempt + 1)
                    time.sleep(0.2 * (_attempt + 1))

    # ── inert docked-contract stubs ──
    def on_turn(self, *a, **k):
        return None

    def on_memory_write(self, *a, **k):
        return {"status": "ignored"}

    def on_session_end(self, *a, **k):
        return None

    def prefetch(self, *a, **k):
        return ""

    def system_prompt_block(self):
        return ""

    def shutdown(self):
        # T-053: stop the async ingest worker; queued/running rows survive in
        # ingest_jobs — the next initialize recovers them (C5).
        self._worker_stop.set()

    @property
    def db_path(self):
        return self._store_path

    def export(self):
        chunks = 0
        docs = 0
        if self._store is not None:
            try:
                chunks = self._store.execute("SELECT COUNT(*) FROM vecchunks").fetchone()[0]
                docs = self._store.execute(
                    "SELECT COUNT(DISTINCT source_ref) FROM vecchunks").fetchone()[0]
            except (sqlite3.OperationalError, sqlite3.DatabaseError):
                pass
        return {"name": self.name, "best_for": self.best_for, "limits": self.limits,
                "search": list(self.card_modes()), "write": self.writeable,
                "built_in": True, "vec": self._vec_ok, "model": self._model,
                "store": str(self._store_path) if self._store_path else None,
                "chunks": chunks, "documents": docs,
                "vec_gap": None if self._vec_ok else self._vec_gap}


def export_backend():
    return VecBackend()
