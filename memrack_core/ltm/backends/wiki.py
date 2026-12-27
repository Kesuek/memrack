"""wiki.py — built-in "wiki" backend: page index over a markdown tree (get + put).

The backend keeps NO database. It indexes an existing markdown wiki
(`~/wiki/main` by default, `wiki_root` in the provider config) and searches
whole pages:

- **Index model:** `{relative_path: (mtime, size, text)}` in RAM. `rescan()` is
  STAT-FIRST: every page is stat()ed and only a page whose mtime/size differs
  from its index entry is read; a page whose file left the tree is a tombstone
  (out of the index, honestly counted). `last_rescan` carries the breakdown
  (`new`, `changed`, `deleted`, `reads`).
- **Hits:** `kind="page"`, `target = wiki:<rel>:L<first-match-line>` (one entry
  per hit — the collapse law), `snippet` = the matching 3-line window.
- **Scoring:** deterministic AND-gate over the query tokens; a match in the
  title (first line) adds 3.0, every body line containing a token adds 1.0;
  ties break by target path.
- **get(target):** accepts `wiki:<rel>` and `wiki:<rel>:L<n>` (the anchor is
  dropped) and returns the WHOLE page; result `target` is canonical
  `wiki:<rel>`, `rev = sha256(content)`.
- **put(target, content, *, base_rev=None):** optimistic replace — an existing
  page is only written when `base_rev` equals its current `rev` (otherwise
  `conflict` with the current rev and nothing written); a missing page is
  `created` when `base_rev is None`. Paths stay inside the wiki root
  (`kernel.paths.contained`), only `.md` pages are accepted, the write is
  atomic (`kernel.paths.atomic_write_text`) and the index is refreshed at once.

No Hermes import, no memory-provider wrapper: this backend owns pages only.
"""

from __future__ import annotations

import hashlib
import re
import stat
import threading
import time
from collections.abc import Mapping
from datetime import datetime, timezone
from pathlib import Path

from memrack_core.kernel.contracts import utc_now_iso
from memrack_core.kernel.log import get_logger
from memrack_core.kernel.paths import atomic_write_text, contained
from ..sdk import MemrackBackend

__all__ = ["WikiBackend", "WikiIndex", "export_backend"]

_LOG = get_logger("ltm.wiki")

_BACKEND_NAME = "wiki"
_TARGET_PREFIX = "wiki:"
_ANCHOR_RE = re.compile(r":L\d+$")
_TOKEN_RE = re.compile(r"[\w\-\.\:/]+", re.UNICODE)
_TITLE_WEIGHT = 3.0
_BODY_LINE_WEIGHT = 1.0

_HIT_FIELDS = ("backend", "kind", "rank", "target", "snippet", "ts")


def _sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _iso_from_mtime(mtime, fallback: str) -> str:
    try:
        return datetime.fromtimestamp(float(mtime), tz=timezone.utc).strftime(
            "%Y-%m-%dT%H:%M:%S.%fZ"
        )
    except (TypeError, ValueError, OSError, OverflowError):
        return fallback


def _validate_k(k) -> int:
    if isinstance(k, bool) or not isinstance(k, int) or k < 1:
        raise ValueError(f"invalid search limit k {k!r} (expected a positive int)")
    return k


class WikiIndex:
    """In-memory page index over a markdown tree; pure stdlib, testable standalone."""

    def __init__(self, root, session_id: str = "") -> None:
        self._root = Path(str(root or (Path.home() / "wiki" / "main"))).expanduser().resolve()
        self._session_id = session_id or ""
        self._index: dict[str, tuple[float, int, str]] = {}
        self._lock = threading.RLock()
        self.last_rescan: dict = {"new": [], "changed": [], "deleted": [], "reads": 0}
        self.rescan()

    @property
    def root(self) -> Path:
        return self._root

    @property
    def pages(self) -> int:
        return len(self._index)

    def rescan(self) -> int:
        """Refresh pass, STAT-FIRST: read only pages whose mtime/size moved.

        Returns the number of index changes (new + changed + deleted); the
        per-pass breakdown lands in `last_rescan`.
        """
        if not self._root.is_dir():
            with self._lock:
                self._index = {}
                self.last_rescan = {"new": [], "changed": [], "deleted": [], "reads": 0}
            return 0
        fresh: dict[str, tuple[float, int, str]] = {}
        new_pages: list[str] = []
        changed_pages: list[str] = []
        reads = 0
        with self._lock:
            cached_index = dict(self._index)
        for md in self._root.rglob("*.md"):
            rel = md.relative_to(self._root).as_posix()
            try:
                st = md.stat()  # stat FIRST — the read is the expensive half
            except OSError:
                continue  # vanished between glob and stat — next pass decides
            mtime, size = st.st_mtime, st.st_size
            cached = cached_index.get(rel)
            if cached is not None and cached[0] == mtime and cached[1] == size:
                fresh[rel] = cached  # unchanged — the cached text rides, no read
                continue
            try:
                text = md.read_text(encoding="utf-8", errors="replace")
            except OSError:
                continue
            reads += 1
            (new_pages if cached is None else changed_pages).append(rel)
            fresh[rel] = (mtime, size, text)
        deleted = [rel for rel in cached_index if rel not in fresh]
        with self._lock:
            self._index = fresh
            self.last_rescan = {
                "new": sorted(new_pages),
                "changed": sorted(changed_pages),
                "deleted": sorted(deleted),
                "reads": reads,
            }
        total = len(new_pages) + len(changed_pages) + len(deleted)
        if total:
            _LOG.info(
                "wiki index: %d pages (%d new, %d changed, %d deleted), %d page reads",
                len(fresh),
                len(new_pages),
                len(changed_pages),
                len(deleted),
                reads,
            )
        return total

    def upsert(self, rel: str, text: str) -> None:
        """Put one freshly written page into the index (no rescan needed)."""
        path = self._root / rel
        try:
            st = path.stat()
            mtime, size = st.st_mtime, st.st_size
        except OSError:
            mtime, size = time.time(), len(text.encode("utf-8"))
        with self._lock:
            self._index[rel] = (mtime, size, text)

    def page(self, rel: str) -> tuple[float, int, str] | None:
        """Refresh, then return `(mtime, size, text)` for one page or None."""
        with self._lock:
            self.rescan()
            return self._index.get(rel)

    def search(self, query, mode, k, session_id: str = "") -> list[dict]:
        """Page hits: token-AND, title boost, rank 1..k; ties break by target."""
        if mode != "fts":
            raise ValueError(
                f"this engine carries mode 'fts' only (got {mode!r})"
            )
        _validate_k(k)
        if not isinstance(query, str):
            raise ValueError(f"invalid search query {query!r} (expected str)")
        with self._lock:
            self.rescan()
            snapshot = dict(self._index)
        tokens = [t.lower() for t in _TOKEN_RE.findall(query) if len(t) > 1]
        if not tokens:
            return []
        now_iso = utc_now_iso()
        scored: list[dict] = []
        for rel, (stored_mtime, _size, text) in snapshot.items():
            lines = text.splitlines()
            body = [line.lower() for line in lines]
            title = (lines[0] if lines else "").lower()
            score = 0.0
            first_line: int | None = None
            for tok in tokens:
                if not any(tok in line for line in body):
                    score = -1.0  # AND semantics: one missing token kills the page
                    break
                if tok in title:
                    score += _TITLE_WEIGHT
                score += _BODY_LINE_WEIGHT * sum(1 for line in body if tok in line)
                if first_line is None:
                    first_line = next(
                        i for i, line in enumerate(body, 1) if tok in line
                    )
            if score > 0:
                anchor = f":L{first_line}" if first_line else ""
                scored.append(
                    {
                        "backend": _BACKEND_NAME,
                        "kind": "page",
                        "rank": 0,
                        "target": f"{_TARGET_PREFIX}{rel}{anchor}",
                        "snippet": self._snippet(lines, first_line),
                        "ts": _iso_from_mtime(stored_mtime, now_iso),
                        "score": score,
                    }
                )
        scored.sort(key=lambda hit: (-hit["score"], hit["target"]))
        out: list[dict] = []
        for i, hit in enumerate(scored[:k], 1):
            hit["rank"] = i
            out.append({name: hit[name] for name in _HIT_FIELDS})
        return out

    @staticmethod
    def _snippet(lines: list[str], at: int | None) -> str:
        if not at or not lines:
            return ""
        lo, hi = max(0, at - 2), min(len(lines), at + 1)
        return " | ".join(line.strip()[:120] for line in lines[lo:hi] if line.strip())


class WikiBackend(MemrackBackend):
    """Markdown wiki backend: page search, whole-page get, revision-checked put."""

    name = _BACKEND_NAME
    best_for = (
        "structural knowledge / whole pages (rules, relationships) stored as "
        "markdown pages"
    )
    limits = (
        "only .md pages inside the wiki root; no atomic facts and no ingest; "
        "search is lexical (token AND), not semantic; writes stay on disk "
        "(no git commit)"
    )
    search_modes = ("fts",)
    built_in = True

    def __init__(self) -> None:
        super().__init__()
        self._index: WikiIndex | None = None
        self._session_id = ""

    # ── lifecycle ──

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        cfg = provider_config if isinstance(provider_config, Mapping) else {}
        raw_root = cfg.get("wiki_root")
        root = (
            Path(str(raw_root)).expanduser()
            if raw_root
            else (Path.home() / "wiki" / "main")
        )
        with self._lock:
            self._session_id = session_id if isinstance(session_id, str) else ""
            self._index = WikiIndex(root, session_id=self._session_id)

    def _engine(self) -> WikiIndex:
        if self._index is None:
            raise RuntimeError("wiki backend is not initialized")
        return self._index

    @property
    def root(self) -> Path | None:
        return self._index.root if self._index is not None else None

    def shutdown(self) -> None:
        with self._lock:
            self._index = None

    def card_modes(self) -> tuple[str, ...]:
        # The mode is lexical search over a local tree: no environment probe
        # can take it away, a missing tree is simply an empty index.
        return tuple(self.search_modes)

    # ── targets ──

    @staticmethod
    def _rel_from_target(target) -> str | None:
        """`wiki:<rel>` / `wiki:<rel>:L<n>` / bare `<rel>` → `<rel>` (anchor dropped)."""
        if not isinstance(target, str):
            return None
        text = target.strip()
        if not text:
            return None
        if text.startswith(_TARGET_PREFIX):
            text = text[len(_TARGET_PREFIX):]
        anchor = _ANCHOR_RE.search(text)
        if anchor is not None:
            text = text[:anchor.start()]
        return text or None

    @staticmethod
    def _canonical(rel: str) -> str:
        return f"{_TARGET_PREFIX}{rel}"

    # ── search ──

    def search(self, query, mode, k, session_id="") -> list[dict]:
        with self._lock:
            engine = self._engine()
            return engine.search(query, mode, k, session_id=session_id)

    # ── get ──

    def get(self, target) -> dict | None:
        """Whole page for `wiki:<rel>` or `wiki:<rel>:L<n>`; None when absent."""
        rel = self._rel_from_target(target)
        if rel is None:
            return None
        with self._lock:
            engine = self._engine()
            path = contained(engine.root, *rel.split("/"))
            if path.suffix != ".md":
                return None
            entry = engine.page(rel)
            if entry is None:
                return None
            mtime, size, text = entry
            return {
                "target": self._canonical(rel),
                "kind": "page",
                "content": text,
                "rev": _sha256(text),
                "ts": _iso_from_mtime(mtime, utc_now_iso()),
                "meta": {
                    "rel": rel,
                    "lines": len(text.splitlines()),
                    "bytes": size,
                },
            }

    # ── put ──

    def put(self, target, content, *, base_rev=None) -> dict:
        """Revision-checked page write; see the module docstring for the law."""
        rel = self._rel_from_target(target)
        if rel is None:
            raise ValueError(f"invalid wiki target {target!r}")
        if not isinstance(content, str):
            raise ValueError(
                f"invalid content {content!r} (expected str)"
            )
        try:
            content.encode("utf-8")
        except UnicodeEncodeError as exc:
            raise ValueError(f"invalid content: not UTF-8 encodable ({exc})") from exc
        with self._lock:
            engine = self._engine()
            path = contained(engine.root, *rel.split("/"))
            if path.suffix != ".md":
                raise ValueError(
                    f"wiki pages must be .md (got {rel!r})"
                )
            if path.exists() and not path.is_file():
                raise ValueError(f"wiki target is not a regular file: {rel!r}")
            canonical = self._canonical(rel)
            if path.is_file():
                current = path.read_text(encoding="utf-8", errors="replace")
                current_rev = _sha256(current)
                if base_rev != current_rev:
                    return {
                        "status": "conflict",
                        "target": canonical,
                        "rev": current_rev,
                    }
                mode = stat.S_IMODE(path.stat().st_mode)
                status = "written"
            else:
                if base_rev is not None:
                    return {"status": "conflict", "target": canonical, "rev": None}
                mode = 0o644
                status = "created"
            atomic_write_text(path, content, mode=mode)
            engine.upsert(rel, content)
            return {"status": status, "target": canonical, "rev": _sha256(content)}

    # ── provider hooks (inert: the wiki keeps its own notes) ──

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


def export_backend() -> WikiBackend:
    return WikiBackend()
