"""sdk.py — backend base class and FTS helpers for LTM backends.

Optional backend surface (protocol documentation only — these methods are
deliberately NOT defined on the base class, because capability detection is
`callable(...)`; a base stub would fake every capability):

- search(query, mode, k, session_id="") -> list[Hit]
- get(target) -> dict | None
- write(kind, content, *, tags=None, target_hint=None, session_id="") -> dict
- put(target, content, *, base_rev=None) -> dict
- add_source(source_ref, *, text=None, path=None, chunk_chars=1200,
             chunk_overlap=0, pages=None) -> dict
  + ingest_status(source_ref) -> dict | None
  + remove_source(source_ref) -> dict
- touch(ids) -> None | int
- tool_schemas (property/attribute) + handle_tool_call(tool_name, args, **kw)

A backend implements only what it can do; conformance checks presence, never
a flag.
"""

from __future__ import annotations

import re
import threading

__all__ = ["MemrackBackend", "fts_match_tokens"]

_COLUMN_PREFIX_RE = re.compile(r"(\w+):")
_TOKEN_SPLIT_RE = re.compile(r"\W+")


def fts_match_tokens(query, *, columns=None) -> str:
    """Build a safe fts5 MATCH fragment (`columns`: Iterable[str] | None).

    Note: `columns` is materialized to a tuple once, so generators/iterators
    behave exactly like tuples/lists (deliberate hardening over the old SDK).

    Tokens are quoted individually (hyphen/colon safe), implicit AND over
    tokens; with `columns`, emits column-qualified OR per column. Advanced
    passthrough only for a real leading `word:` naming one of `columns` —
    stray colons (times 10:30, URLs http://x) are quoted, never raw.
    """
    # columns is an Iterable[str] — materialize once (generators must not be drained
    # twice: prefix check and OR output read the same tuple)
    cols = tuple(columns) if columns else ()
    text = (query or "").strip().replace('"', "")
    prefix = _COLUMN_PREFIX_RE.match(text)
    if prefix and cols and prefix.group(1) in cols:
        return text
    tokens = [t for t in _TOKEN_SPLIT_RE.split(text) if t]
    if not tokens:
        return ""
    quoted = [f'"{t}"' for t in tokens]
    if cols:
        return " OR ".join(f"{c}:({' '.join(quoted)})" for c in cols)
    return " ".join(quoted)


class MemrackBackend:
    """Base class for LTM backends.

    Required: name (attr) and initialize(...). Optional hooks have no-op
    defaults. Optional engine methods (search/get/write/put/ingest/touch/
    tools) are intentionally absent — implementing them is what advertises
    the capability (`callable(...)`).

    Shared state must sit behind self._lock (reentrant RLock): hooks may be
    called from worker threads and locked methods may call each other.
    """

    name: str = ""
    best_for: str = ""
    limits: str = ""
    search_modes: tuple[str, ...] = ()
    built_in: bool = False

    def __init__(self) -> None:
        self._lock = threading.RLock()

    def initialize(
        self, session_id="", hermes_home=None, provider_config=None, **kwargs
    ) -> None:
        raise NotImplementedError(
            "backend implements initialize() — store/connections, no network in probes"
        )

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

    def shutdown(self):
        return None

    def card_modes(self) -> tuple[str, ...]:
        """Default: static modes. Override for env-dependent capability sets."""
        return tuple(self.search_modes)
