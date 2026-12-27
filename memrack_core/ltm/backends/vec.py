"""vec.py — built-in "vec" backend: an autonomous document store over embeddings.

The store carries its OWN corpus as chunks (`plugin-data/memrack/vec-index.db`):

  - `vecchunks`  (id PK, source_ref, chunk_idx, content, hash, ts),
                 UNIQUE(source_ref, chunk_idx)
  - `facts_vec2` (vec0 embeddings; rowid = chunk id)
  - `chunk_heat` (chunk_id PK, heat) — the own per-chunk heat counter
  - `idx_meta`   (key, value) — store markers
  - `ingest_jobs` (the queue table of the documented store shape; the async
                 worker lives in the ingest slice, not here)

Ingest is synchronous in this slice: `add_source()` chunks the source
(sentence boundaries, hard split for over-long sentences), prefixes every chunk
with the sibling `<stem>-kontext.md` context header when the source is a file,
embeds batch-wise and REPLACES the chunks of the same `source_ref`. No LLM
calls; the embedder is the only model contact (local Ollama by default, an
OpenAI-compatible endpoint on request, or an injected embedder).

`sqlite_vec` is an optional third-party dependency and is imported lazily; when
it is missing — or the embedder does not answer — the backend initializes
honestly with NO carried mode and reports the gap on its card.

Capabilities: search ("vec"), get, add_source/ingest_status/remove_source,
touch. No write, no put.
"""

from __future__ import annotations

import errno
import hashlib
import json
import os
import re
import sqlite3
import stat
from collections.abc import Mapping, Sequence
from pathlib import Path

from memrack_core.kernel.contracts import utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import (
    PathEscapeError,
    PathLawError,
    VEC_DB_NAME,
    assert_scope_contained,
    assert_store_fd_current,
    default_hermes_home,
    open_scope_dirs,
    scope_paths,
)
from ..sdk import MemrackBackend

__all__ = ["VecBackend", "chunk_text", "export_backend"]

_LOG = get_logger("ltm.vec")

_EMBED_MODEL = "nomic-embed-text"
_OLLAMA_HOST = "http://127.0.0.1:11434"

_SENTENCE_RE = re.compile(r"[^.!?\n]*[.!?…]+[\"')\]]?\s*")
_PDF_HINT = (
    "pdf ingest is not wired in this backend: it needs the optional pypdf "
    "dependency; extract the text to .md/.txt first"
)
_SIDECAR_KEY_PATTERNS = (
    "**Verfahren.**",
    "**Dokument.**",
    "**Parteien.**",
    "**Auftrag und These.**",
)
_SIDECAR_MAX_CHARS = 280
_TARGET_PREFIX = "vec:"
_CHUNK_REF_SEP = "#c"
_MAX_CHUNK_CHARS = 8000
_MIN_CHUNK_CHARS = 50


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8", "replace")).hexdigest()


def _validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"invalid search limit k {k!r} (expected a positive int)")
    return k


def _sidecar_context(path, source_ref=None, max_chars: int = _SIDECAR_MAX_CHARS) -> str:
    """Chunk-level context prefix from a sibling `<stem>-kontext.md` sidecar.

    Every chunk gets one small identity line so chunk-level recall does not
    depend on the chunk carrying the institution/case identifier itself. The
    source of truth is the sidecar's first `#` heading (else the frontmatter
    title) plus the first key line (`**Verfahren.**` / `**Dokument.**` /
    `**Parteien.**` / `**Auftrag und These.**`). Returns "" when there is no
    sidecar or anything fails — fail-soft, ingest must never break on sidecar
    metadata. `source_ref` is accepted for call-site parity and unused.
    """
    try:
        if not path:
            return ""
        resolved = Path(str(path)).expanduser().resolve()
        sidecar = resolved.parent / (resolved.stem + "-kontext.md")
        if not sidecar.is_file():
            return ""
        raw = sidecar.read_text(encoding="utf-8", errors="replace")[:8000]
    except Exception:
        return ""
    title = heading = key = ""
    match = re.search(r"^title:\s*(.+)$", raw, re.M)
    if match:
        title = match.group(1).strip().strip("\"'")[:120]
    match = re.search(r"^#\s+(.+)$", raw, re.M)
    if match:
        heading = match.group(1).strip()[:140]
    base = heading or title
    for pattern in _SIDECAR_KEY_PATTERNS:
        idx = raw.find(pattern)
        if idx >= 0:
            key = raw[idx + len(pattern):].split("\n", 1)[0].strip()[:120]
            break
    out = " — ".join(part for part in (base, key) if part).strip()
    return out[:max_chars]


def chunk_text(text: str, chunk_chars: int = 1200, chunk_overlap: int = 0) -> list[str]:
    """Mechanical chunking: sentence boundaries when possible, a hard split
    when a single sentence exceeds the window — no LLM calls."""
    size = max(_MIN_CHUNK_CHARS, min(int(chunk_chars), _MAX_CHUNK_CHARS))
    overlap = max(0, min(int(chunk_overlap), size // 2))
    raw = text or ""
    sentences: list[str] = []
    pos = 0
    while pos < len(raw):
        match = _SENTENCE_RE.match(raw, pos)
        if match and match.end() < len(raw):
            sentences.append(raw[pos:match.end()])
            pos = match.end()
        else:
            sentences.append(raw[pos:])
            pos = len(raw)
    chunks: list[str] = []
    buf = ""
    for sentence in sentences:
        sentence = sentence.strip()
        if not sentence:
            continue
        while len(sentence) > size:  # hard split of an over-long sentence
            if buf:
                chunks.append(buf)
                buf = ""
            chunks.append(sentence[:size])
            sentence = sentence[size:]
        candidate = f"{buf} {sentence}".strip() if buf else sentence
        if len(candidate) <= size:
            buf = candidate
        else:
            if buf:
                chunks.append(buf)
            buf = sentence
    if buf:
        chunks.append(buf)
    if overlap and len(chunks) > 1:
        carried = [chunks[0]]
        for i in range(1, len(chunks)):
            tail = chunks[i - 1][-overlap:]
            carried.append(f"{tail} {chunks[i]}".strip())
        chunks = carried
    return chunks


class VecBackend(MemrackBackend):
    """Autonomous document store over a local embedding model (sqlite-vec)."""

    name = "vec"
    best_for = (
        "autonomous document corpus: ingest .md/.txt into chunks and recall "
        "them semantically via a local embedding model (sqlite-vec)"
    )
    limits = (
        "an INDEPENDENT corpus — only what was ingested here is in; text "
        "sources only (pdf extraction is not wired); requires a reachable "
        "embedder and the optional sqlite-vec engine; the card carries no "
        "mode when either is missing"
    )
    search_modes = ("vec",)
    built_in = True

    def __init__(self, embedder=None) -> None:
        super().__init__()
        self._embedder = embedder
        self._store: sqlite3.Connection | None = None
        self._store_path: Path | None = None
        self._provider_config: dict = {}
        self._hermes_home: Path | None = None
        self._model = _EMBED_MODEL
        self._host = _OLLAMA_HOST
        self._batch = 8
        self._vec_ok = False
        self._vec_gap = "not initialized"

    # ── lifecycle ──

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        config = provider_config if isinstance(provider_config, Mapping) else {}
        self._provider_config = dict(config)
        home = Path(hermes_home).expanduser() if hermes_home else default_hermes_home()
        self._hermes_home = home.resolve()
        self._model = str(self._provider_config.get("embedding_model") or _EMBED_MODEL)
        self._host = str(self._provider_config.get("ollama_host") or _OLLAMA_HOST)
        try:
            self._batch = max(1, int(self._provider_config.get("vec_backfill_batch") or 8))
        except (TypeError, ValueError):
            self._batch = 8
        paths = scope_paths(home)
        with self._lock:
            self._close()
            self._vec_ok = False
            self._vec_gap = "embedder not probed yet"
            assert_scope_contained(paths)
            store_fd = open_scope_dirs(paths)
            try:
                conn = self._open_store(store_fd)
                self._upgrade_store(conn)
                assert_store_fd_current(store_fd, paths)
            except BaseException:
                os.close(store_fd)
                raise
            os.close(store_fd)
            self._store = conn
            self._store_path = paths.vec_db
            if not self._probe():
                _LOG.info("vec backend degraded: %s", self._vec_gap)
                return
            try:
                import sqlite_vec

                conn.enable_load_extension(True)
                sqlite_vec.load(conn)
                conn.enable_load_extension(False)
                dim = self._dimension()
                self._adopt_dim(dim)
                conn.commit()
                self._vec_ok = bool(dim) and "mismatch" not in self._vec_gap
            except (sqlite3.OperationalError, AttributeError) as exc:
                self._vec_ok = False
                self._vec_gap = f"extension/store setup failed: {exc}"
                _LOG.warning("vec backend degraded: %s", exc)
            if self._vec_ok:
                _LOG.info("vec backend ready (%s, store %s)", self._model, self._store_path)
            else:
                _LOG.warning("vec backend unavailable: %s", self._vec_gap)

    @staticmethod
    def _open_store(store_fd: int) -> sqlite3.Connection:
        """Open the store through the pinned store-dir fd (no symlink walk)."""
        try:
            entry_fd = os.open(
                VEC_DB_NAME,
                os.O_RDWR | os.O_CREAT | os.O_NOFOLLOW,
                0o600,
                dir_fd=store_fd,
            )
        except OSError as exc:
            if exc.errno == errno.ELOOP:
                raise PathEscapeError(
                    f"symlinked store entry not allowed: {VEC_DB_NAME}"
                ) from exc
            raise PathLawError(f"cannot open vec store {VEC_DB_NAME}: {exc}") from exc
        try:
            st = os.fstat(entry_fd)
            if not stat.S_ISREG(st.st_mode):
                raise PathLawError(f"vec store entry is not a regular file: {VEC_DB_NAME}")
            try:
                os.fchmod(entry_fd, 0o600)
            except OSError as exc:
                _LOG.warning("vec store chmod failed: %s", exc)
        finally:
            os.close(entry_fd)
        try:
            conn = sqlite3.connect(
                f"file:/proc/self/fd/{store_fd}/{VEC_DB_NAME}?mode=rw",
                uri=True,
                check_same_thread=False,
                timeout=5.0,
            )
        except sqlite3.Error as exc:
            raise PathLawError(f"cannot connect vec store {VEC_DB_NAME}: {exc}") from exc
        conn.execute("PRAGMA busy_timeout=3000")
        return conn

    def _close(self) -> None:
        if self._store is not None:
            try:
                self._store.close()
            except sqlite3.Error:
                _LOG.warning("vec store close failed")
            finally:
                self._store = None

    def _upgrade_store(self, conn: sqlite3.Connection) -> None:
        """Create the store tables (idempotent); embedder-independent."""
        conn.executescript(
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
            "  error TEXT, created_at TEXT, updated_at TEXT);"
        )
        row = conn.execute(
            "SELECT value FROM idx_meta WHERE key='version_law'").fetchone()
        if row is None:
            conn.execute(
                "INSERT INTO idx_meta(key, value) VALUES('version_law', ?)",
                ("t047-vec-autonomous",))
        conn.commit()

    def shutdown(self) -> None:
        with self._lock:
            self._close()
            self._vec_ok = False
            self._vec_gap = "vec backend was shut down — initialize() to reopen the store"

    @property
    def db_path(self) -> Path | None:
        return self._store_path

    def _connection(self) -> sqlite3.Connection:
        if self._store is None:
            raise RuntimeError("vec backend is not initialized")
        return self._store

    def card_modes(self) -> tuple[str, ...]:
        return ("vec",) if self._vec_ok else ()

    # ── embedder probe / embedding ──

    def _resolve_embedder(self) -> tuple[str, str, str]:
        style = str(self._provider_config.get("embedding_endpoint") or "ollama")
        style = style.strip().lower()
        if style not in ("ollama", "openai"):
            style = "ollama"
        base = str(self._provider_config.get("embedding_base_url") or "").strip().rstrip("/")
        key_env = str(self._provider_config.get("embedding_api_key_env") or "").strip()
        return style, base, key_env

    @staticmethod
    def _api_key(key_env: str) -> str:
        if not key_env:
            return ""
        return os.environ.get(key_env, "")

    def _probe(self) -> bool:
        try:
            import sqlite_vec  # noqa: F401
        except ImportError:
            self._vec_gap = "sqlite-vec package not installed (optional dep)"
            return False
        if self._embedder is not None:
            self._vec_gap = ""
            return True
        style, base, key_env = self._resolve_embedder()
        if style == "openai":
            return self._probe_openai(base, key_env)
        import urllib.request

        try:
            with urllib.request.urlopen(
                self._host.rstrip("/") + "/api/tags", timeout=1
            ) as resp:
                tags = json.load(resp)
        except Exception as exc:
            self._vec_gap = f"{self._host} not reachable: {exc}"
            return False
        names = [str(m.get("name", "")).split(":")[0] for m in tags.get("models", [])]
        if self._model not in names:
            self._vec_gap = f"embedding model {self._model!r} not pulled (ollama list)"
            return False
        self._vec_gap = ""
        return True

    def _probe_openai(self, base: str, key_env: str) -> bool:
        """Ready = the endpoint answers /models (the model id itself is not gated)."""
        if not base:
            self._vec_gap = (
                "openai embedder selected but embedding_base_url not set "
                "(e.g. the provider profile's inference url)"
            )
            return False
        import urllib.error
        import urllib.request

        headers = {"Content-Type": "application/json"}
        key = self._api_key(key_env)
        if key_env and not key:
            self._vec_gap = (
                f"embedding key {key_env!r} unavailable (env unset) — "
                "no Authorization header sent"
            )
            return False
        if key:
            headers["Authorization"] = "Bearer " + key
        try:
            request = urllib.request.Request(base + "/models", headers=headers)
            with urllib.request.urlopen(request, timeout=10) as resp:
                resp.read()
        except urllib.error.HTTPError as exc:
            self._vec_gap = (
                f"{base}/models answered HTTP {exc.code} (check "
                f"embedding_api_key_env {key_env!r} / the provider token)"
            )
            return False
        except Exception as exc:
            self._vec_gap = f"{base} not reachable: {exc}"
            return False
        self._vec_gap = ""
        return True

    def _embed(self, texts: Sequence[str], timeout: int = 300) -> list[list[float]]:
        if self._embedder is not None:
            return self._embed_injected(texts)
        import urllib.request

        style, base, key_env = self._resolve_embedder()
        body = json.dumps({"model": self._model, "input": list(texts)}).encode("utf-8")
        if style == "openai":
            headers = {"Content-Type": "application/json"}
            key = self._api_key(key_env)
            if key:
                headers["Authorization"] = "Bearer " + key
            request = urllib.request.Request(base + "/embeddings", data=body, headers=headers)
            with urllib.request.urlopen(request, timeout=timeout) as resp:
                data = json.load(resp)
            out: list[list[float]] = []
            for item in data.get("data") or []:
                emb = item.get("embedding")
                if emb is None:
                    raise RuntimeError("embedding endpoint returned no embedding vector")
                out.append([float(x) for x in emb])
            return out
        request = urllib.request.Request(
            self._host.rstrip("/") + "/api/embed",
            data=body,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(request, timeout=timeout) as resp:
            data = json.load(resp)
        return list(data.get("embeddings") or [])

    def _embed_injected(self, texts: Sequence[str]) -> list[list[float]]:
        target = self._embedder
        call = target if callable(target) else getattr(target, "embed", None)
        if not callable(call):
            raise RuntimeError(
                "injected embedder is neither callable nor has an embed() method"
            )
        result = call(list(texts))
        return [[float(x) for x in vec] for vec in (result or [])]

    def _dimension(self) -> int | None:
        try:
            vecs = self._embed(["memrack dimension probe"])
        except Exception as exc:
            self._vec_gap = f"dimension probe failed: {type(exc).__name__}: {exc}"
            return None
        if not vecs or not vecs[0]:
            self._vec_gap = "dimension probe returned no embedding"
            return None
        return len(vecs[0])

    def _adopt_dim(self, dim: int | None) -> None:
        store = self._connection()
        if dim is None:
            self._vec_ok = False
            return
        exists = store.execute(
            "SELECT 1 FROM sqlite_master WHERE type='table' AND name='facts_vec2'"
        ).fetchone()
        if exists is None:
            store.executescript(
                f"CREATE VIRTUAL TABLE IF NOT EXISTS facts_vec2 USING vec0(embedding float[{dim}]);"
            )
            return
        row = store.execute(
            "SELECT vec_length(embedding) FROM facts_vec2 LIMIT 1").fetchone()
        if row and row[0] is not None and int(row[0]) != dim:
            self._vec_ok = False
            self._vec_gap = (
                f"vec dimension mismatch: index expects {row[0]}, model "
                f"{self._model!r} produces {dim}"
            )
            _LOG.warning("vec backend degraded: %s", self._vec_gap)

    # ── ingest (synchronous) ──

    def _resolve_chunk_params(self, chunk_chars, chunk_overlap) -> tuple[int, int]:
        try:
            chars = int(chunk_chars if chunk_chars is not None else 1200)
            overlap = int(chunk_overlap if chunk_overlap is not None else 0)
        except (TypeError, ValueError) as exc:
            raise ValueError(
                f"invalid chunk parameters {chunk_chars!r}/{chunk_overlap!r}"
            ) from exc
        return chars, overlap

    def add_source(self, source_ref, *, text=None, path=None, chunk_chars=1200,
                   chunk_overlap=0, pages=None) -> dict:
        """Ingest one source: read → chunk → embed-batched → replace by `source_ref`.

        Exactly one of `text`/`path` is required. Re-ingesting a `source_ref`
        REPLACES its chunks, so a refresh is idempotent. Synchronous: the
        result is `status="ingested"` with `chunks_total == chunks_done`.
        """
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError(
                "source_ref required (a stable reading reference, "
                "e.g. a wiki path or a file path)"
            )
        source_ref = source_ref.strip()
        if (text is None) == (path is None):
            raise ValueError("exactly ONE of text/path is required")
        chars, overlap = self._resolve_chunk_params(chunk_chars, chunk_overlap)
        if text is not None and not isinstance(text, str):
            raise ValueError(f"invalid text {text!r} (expected str)")
        if not self._vec_ok:
            raise RuntimeError(f"vec store not ready: {self._vec_gap}")
        if path is not None:
            text = self._read_source(path, pages)
        text = str(text or "")
        if not text.strip():
            raise ValueError("source text is empty — nothing to ingest")
        chunks = chunk_text(text, chunk_chars=chars, chunk_overlap=overlap)
        if not chunks:
            raise ValueError("source text produced no chunks")
        if path is not None:
            header = _sidecar_context(path, source_ref)
            if header:
                # The header rides on EVERY chunk (chunk-level context prefix);
                # it slightly exceeds chunk_chars — acceptable against the
                # embedder's token window.
                chunks = [f"[{header}] {chunk}" for chunk in chunks]
        vecs: list[list[float]] = []
        for start in range(0, len(chunks), self._batch):
            window = chunks[start:start + self._batch]
            got = self._embed(window)
            if len(got) != len(window):
                raise RuntimeError(
                    f"embedding count mismatch: {len(got)} != {len(window)}"
                )
            vecs.extend(got)
        import sqlite_vec

        ts = utc_now_iso()
        with self._lock:
            store = self._connection()
            old_ids = [
                row[0]
                for row in store.execute(
                    "SELECT id FROM vecchunks WHERE source_ref = ?", (source_ref,)
                ).fetchall()
            ]
            next_id = store.execute(
                "SELECT COALESCE(MAX(id), 0) FROM vecchunks").fetchone()[0] + 1
            try:
                store.execute("DELETE FROM vecchunks WHERE source_ref = ?", (source_ref,))
                if old_ids:
                    store.executemany(
                        "DELETE FROM chunk_heat WHERE chunk_id = ?",
                        [(i,) for i in old_ids],
                    )
                    store.execute(
                        "DELETE FROM facts_vec2 WHERE rowid NOT IN (SELECT id FROM vecchunks)"
                    )
                for i, (chunk, vec) in enumerate(zip(chunks, vecs)):
                    cid = next_id + i
                    store.execute(
                        "INSERT INTO vecchunks(id, source_ref, chunk_idx, content, hash, ts)"
                        " VALUES(?, ?, ?, ?, ?, ?)",
                        (cid, source_ref, i, chunk, _sha256(chunk), ts),
                    )
                    store.execute(
                        "INSERT OR REPLACE INTO facts_vec2(rowid, embedding) VALUES(?, ?)",
                        (cid, sqlite_vec.serialize_float32(vec)),
                    )
                store.commit()
            except sqlite3.Error as exc:
                store.rollback()
                raise RuntimeError(f"vec ingest commit failed: {exc}") from exc
        return {
            "status": "ingested",
            "source_ref": source_ref,
            "chunks_total": len(chunks),
            "chunks_done": len(chunks),
            "replaced": len(old_ids),
        }

    def ingest_status(self, source_ref) -> dict | None:
        """Queue/store view of one source; None when the source was never ingested."""
        if not isinstance(source_ref, str) or not source_ref.strip():
            return None
        source_ref = source_ref.strip()
        with self._lock:
            store = self._connection()
            row = store.execute(
                "SELECT COUNT(*), MAX(ts) FROM vecchunks WHERE source_ref = ?",
                (source_ref,),
            ).fetchone()
        count, ts = int(row[0]), row[1]
        if not count:
            return None
        return {
            "source_ref": source_ref,
            "status": "ingested",
            "chunks_total": count,
            "chunks_done": count,
            "chunks": count,
            "ts": ts,
        }

    def remove_source(self, source_ref) -> dict:
        """Drop every chunk (and its heat) of one source; honest not_found."""
        if not isinstance(source_ref, str) or not source_ref.strip():
            raise ValueError(f"invalid source_ref {source_ref!r} (expected a non-empty str)")
        source_ref = source_ref.strip()
        with self._lock:
            store = self._connection()
            ids = [
                row[0]
                for row in store.execute(
                    "SELECT id FROM vecchunks WHERE source_ref = ?", (source_ref,)
                ).fetchall()
            ]
            if not ids:
                return {"status": "not_found", "source_ref": source_ref,
                        "chunks_removed": 0}
            try:
                store.execute("DELETE FROM vecchunks WHERE source_ref = ?", (source_ref,))
                store.executemany(
                    "DELETE FROM chunk_heat WHERE chunk_id = ?", [(i,) for i in ids]
                )
                store.execute(
                    "DELETE FROM facts_vec2 WHERE rowid NOT IN (SELECT id FROM vecchunks)"
                )
                for key in ("src_hash:" + source_ref, "src_progress:" + source_ref):
                    store.execute("DELETE FROM idx_meta WHERE key = ?", (key,))
                store.commit()
            except sqlite3.Error as exc:
                store.rollback()
                raise RuntimeError(f"vec remove commit failed: {exc}") from exc
        return {"status": "removed", "source_ref": source_ref, "chunks_removed": len(ids)}

    # ── ingest path containment ──

    def _ingest_roots(self) -> list[Path]:
        roots: list[Path] = []
        raw_conf = self._provider_config.get("vec_ingest_roots")
        if raw_conf:
            if isinstance(raw_conf, str):
                raw_conf = [part for part in raw_conf.split(",") if part.strip()]
            for raw in raw_conf:
                roots.append(Path(str(raw)).expanduser().resolve())
        wiki_root = self._provider_config.get("wiki_root")
        if wiki_root:
            roots.append(Path(str(wiki_root)).expanduser().resolve())
        return roots or [Path.home().resolve()]

    def _check_ingest_path(self, path) -> Path:
        """Containment walls: HERMES_HOME, ~/.ssh and .env* names refuse even
        inside a configured root; anything outside the roots refuses too."""
        if not isinstance(path, (str, os.PathLike)):
            raise ValueError(f"invalid ingest path {path!r}")
        resolved = Path(str(path)).expanduser().resolve()
        home = self._hermes_home or default_hermes_home().resolve()
        ssh_dir = (Path.home() / ".ssh").resolve()
        if resolved == home or home in resolved.parents:
            raise PermissionError(f"vec ingest path refused: inside HERMES_HOME — {resolved}")
        if resolved == ssh_dir or ssh_dir in resolved.parents:
            raise PermissionError(f"vec ingest path refused: inside ~/.ssh — {resolved}")
        if any(str(part).startswith(".env") for part in [resolved.name, *resolved.parents]):
            raise PermissionError(f"vec ingest path refused: .env file — {resolved}")
        roots = self._ingest_roots()
        if not any(resolved == root or root in resolved.parents for root in roots):
            raise PermissionError(
                "vec ingest path refused: outside the configured ingest roots "
                "(set vec_ingest_roots in the memrack config to widen) — "
                f"{resolved} (allowed roots: {', '.join(str(r) for r in roots)})"
            )
        return resolved

    def _read_source(self, path, pages=None) -> str:
        """Containment check first, then .md/.txt straight to text.

        `.pdf` fails loud: pdf extraction would need the optional third-party
        `pypdf`, which the core import law does not admit — the honest answer
        is the refusal, never a silent empty corpus entry.
        """
        resolved = self._check_ingest_path(path)
        if not resolved.exists():
            raise FileNotFoundError(f"source path not found: {resolved}")
        if resolved.suffix.lower() == ".pdf":
            raise RuntimeError(_PDF_HINT)
        return resolved.read_text(encoding="utf-8", errors="replace")

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        if mode != "vec":
            raise ValueError(
                f"this engine carries mode {mode!r} not (modes: {list(self.card_modes())})"
            )
        _validate_k(k)
        if not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        with self._lock:
            store = self._connection()
        if not self._vec_ok:
            raise ValueError(f"vec not available: {self._vec_gap}")
        if not query.strip():
            return []
        query_vecs = self._embed([query])
        if not query_vecs:
            return []
        import sqlite_vec

        qvec = sqlite_vec.serialize_float32(query_vecs[0])
        with self._lock:
            rows = store.execute(
                "SELECT v.rowid, v.distance, c.chunk_idx, c.source_ref, c.content, c.ts,"
                " COALESCE(h.heat, 0)"
                " FROM facts_vec2 v JOIN vecchunks c ON c.id = v.rowid"
                " LEFT JOIN chunk_heat h ON h.chunk_id = v.rowid"
                " WHERE v.embedding MATCH ? AND k = ?",
                (qvec, k),
            ).fetchall()
        hits: list[dict] = []
        for i, (cid, dist, cidx, ref, content, ts, heat) in enumerate(rows, 1):
            if content is None:
                continue
            ref_read = f"{_TARGET_PREFIX}{ref}{_CHUNK_REF_SEP}{cidx}"
            hits.append(
                {
                    "backend": self.name,
                    "kind": "doc",
                    "id": cid,
                    "chunk_id": cid,
                    "chunk_idx": cidx,
                    "source_ref": ref,
                    "content": content,
                    "ref": ref_read,
                    "target": ref_read,
                    "rank": i,
                    "ts": ts,
                    "hits": int(heat),
                    "distance": round(float(dist), 4),
                }
            )
        return hits

    # ── get ──

    def get(self, target) -> dict | None:
        """Chunk text + source reference for `vec:<source_ref>#c<chunk_idx>`."""
        if not isinstance(target, str) or not target:
            return None
        if not target.startswith(_TARGET_PREFIX):
            return None
        rest = target[len(_TARGET_PREFIX):]
        source_ref, sep, idx_text = rest.rpartition(_CHUNK_REF_SEP)
        if not sep or not source_ref or not idx_text.isdigit():
            return None
        chunk_idx = int(idx_text)
        with self._lock:
            store = self._connection()
            row = store.execute(
                "SELECT c.id, c.source_ref, c.chunk_idx, c.content, c.ts, c.hash,"
                " COALESCE(h.heat, 0) FROM vecchunks c"
                " LEFT JOIN chunk_heat h ON h.chunk_id = c.id"
                " WHERE c.source_ref = ? AND c.chunk_idx = ?",
                (source_ref, chunk_idx),
            ).fetchone()
        if row is None:
            return None
        cid, ref, cidx, content, ts, content_hash, heat = row
        return {
            "target": f"{_TARGET_PREFIX}{ref}{_CHUNK_REF_SEP}{cidx}",
            "kind": "doc",
            "content": content,
            "rev": None,
            "ts": ts,
            "hits": int(heat),
            "meta": {
                "source_ref": ref,
                "chunk_id": cid,
                "chunk_idx": cidx,
                "hash": content_hash,
            },
        }

    # ── heat ──

    def touch(self, ids) -> int:
        if isinstance(ids, (str, bytes)) or not hasattr(ids, "__iter__"):
            raise ValueError(f"invalid touch ids {ids!r} (expected an iterable of int ids)")
        try:
            candidates = list(ids)
        except TypeError as exc:
            raise ValueError(
                f"invalid touch ids {ids!r} (expected an iterable of int ids)"
            ) from exc
        clean = [
            i
            for i in candidates
            if isinstance(i, int) and not isinstance(i, bool) and i > 0
        ]
        if not clean:
            return 0
        with self._lock:
            store = self._connection()
            try:
                store.executemany(
                    "INSERT INTO chunk_heat(chunk_id, heat) VALUES(?, 1)"
                    " ON CONFLICT(chunk_id) DO UPDATE SET heat = heat + 1",
                    [(i,) for i in clean],
                )
                store.commit()
            except sqlite3.Error as exc:
                store.rollback()
                raise RuntimeError(f"vec touch commit failed: {exc}") from exc
        return len(clean)

    # ── provider hooks (inert: the corpus changes only through add_source) ──

    def on_turn(self, user, assistant, *, session_id=""):
        return None

    def on_memory_write(self, action, target, content, metadata=None, *, session_id=""):
        return None

    def on_session_end(self, messages, *, session_id=""):
        return None

    def prefetch(self, query, *, session_id=""):
        return ""

    def system_prompt_block(self):
        return ""


def export_backend() -> VecBackend:
    return VecBackend()
