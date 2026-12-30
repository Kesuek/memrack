"""provider.py — the Hermes MemoryProvider bridge (L5 adapter).

A thin bridge: every hook maps onto the `MemoryClient` contract and the L2
flows (`flows.automatic_recall`, `flows.context_selection`,
`flows.maintenance`). The adapter never branches on the operating mode — it
asks the injected client for `search`/`write`/`status`/`close` and drives the
working memory itself, so an embedded client and a daemon client behave
identically (`mode` is reported, never used to pick a different code path).

One injection rail (no double injection):
- The provider's `prefetch()` is the per-turn recall rail: it runs
  `automatic_recall` (search `touch=False`) into the session's working memory
  and returns the selected tail block as the host's memory context.
- The ContextEngine's `select_context()` reads the SAME per-session WM and
  appends its tail block only when the prefetched block is not already part
  of the request (see `context_engine.py`) — one content source, never two
  copies of the same block.
- `system_prompt_block()` carries only the static rack/WM orientation (no
  recall content), so the static prompt block and the per-turn context never
  duplicate each other.

Failure discipline: every hook is honest — a failing client or flow yields an
empty string / `None` / an error dict, never an exception into the host.
Thread-safe: one RLock guards the adapter state, the session WM store owns
one RLock for its per-session `WmOps` instances.

Import law: only this package (memrack_hermes) may import Hermes (`agent.*`,
`plugins.*`). The host ABC import is guarded so the module stays importable
without a Hermes tree (tests, standalone runs).
"""

from __future__ import annotations

import dataclasses
import json
import threading
from collections.abc import Mapping
from pathlib import Path
from typing import Any

import memrack_core
from memrack_core.flows import automatic_recall as automatic_recall_flow
from memrack_core.flows import context_selection as context_selection_flow
from memrack_core.flows import maintenance as maintenance_flow
from memrack_core.kernel import config as kernel_config
from memrack_core.kernel import paths as kernel_paths
from memrack_core.kernel.contracts import (
    ScopeKey,
    SearchRequest,
    SelectionPolicy,
)
from memrack_core.kernel.log import get_logger
from memrack_core.tools import registry as tool_registry
from memrack_core.wm.ops import WmOps

__all__ = [
    "PROVIDER_NAME",
    "MemrackMemoryProvider",
    "SessionWmStore",
    "bind_memory_provider",
    "config_value",
]

PROVIDER_NAME = "memrack"

_MIRROR_SKIP_CONTEXTS = ("cron", "subagent")

_LOG = get_logger("memrack_hermes.provider")

_DEFAULT_RECALL_LIMIT = 8
_DEFAULT_PREFETCH_MAX_CHARS = 4000
_MAX_RESULT_LIMIT = 32

_CONFIG_SCHEMA_FIELDS: tuple[dict[str, Any], ...] = (
    {
        "key": "enabled_backends",
        "description": "Rack membership (comma list): base-db is always included "
        "as the floor; wiki/state-episodic/vec opt-in",
        "default": "base-db",
        "choices": [
            "base-db",
            "base-db,state-episodic",
            "base-db,wiki",
            "base-db,state-episodic,wiki",
        ],
    },
    {
        "key": "backend",
        "description": "Force ONE backend for all writes (transition override)",
        "default": "",
        "choices": ["", "base-db", "wiki"],
    },
    {
        "key": "search_top_k",
        "description": "Default result count for memrack_search (max 32)",
        "default": 8,
        "type": "integer",
        "minimum": 1,
        "maximum": 32,
    },
    {
        "key": "daemon.enabled",
        "description": "Bridge to a memrack daemon (loopback HTTP) instead of the "
        "embedded store (one store owner, no silent fallback)",
        "default": "false",
        "choices": ["true", "false"],
    },
    {
        "key": "daemon.url",
        "description": "Base URL of the memrack daemon (default http://127.0.0.1:8765)",
        "default": "",
    },
    {
        "key": "daemon.port",
        "description": "Loopback port of the daemon when no url is given",
        "default": 8765,
        "type": "integer",
    },
    {
        "key": "daemon.token",
        "description": "Bearer token for the daemon (optional, secret)",
        "default": "",
        "secret": True,
    },
    {
        "key": "wm.enabled",
        "description": "Working memory: per-turn prefetch recall + context engine "
        "selection over the session's pinboard",
        "default": "false",
        "choices": ["true", "false"],
    },
    {
        "key": "wm.budget_tokens",
        "description": "Token budget for the selected context tail block",
        "default": 300,
        "type": "integer",
    },
    {
        "key": "dock_retention_days",
        "description": "Days an uninstalled dock card stays parked before removal "
        "(0 = immediately, -1 = never)",
        "default": 14,
        "type": "integer",
    },
    {
        "key": "fanout_timeout_s",
        "description": "Per-backend hook fan-out timeout in seconds",
        "default": 5,
        "type": "number",
    },
    {
        "key": "prefetch_max_chars",
        "description": "Total character budget for the merged prefetch block "
        "(longer blocks truncate with an honest note)",
        "default": 4000,
        "type": "integer",
    },
)


# ── config + WM helpers ──────────────────────────────────────────────────────


def config_value(config: Any, section: str, key: str, default: Any) -> Any:
    """One config value (Config object, nested mapping or flat dotted mapping)."""
    if config is None:
        return default
    if isinstance(config, Mapping):
        nested = config.get(section)
        if isinstance(nested, Mapping) and key in nested:
            return nested[key]
        dotted = f"{section}.{key}"
        if dotted in config:
            return config[dotted]
        if key in config:
            return config[key]
        return default
    holder = getattr(config, section, None)
    if holder is not None:
        if isinstance(holder, Mapping):
            return holder.get(key, default)
        return getattr(holder, key, default)
    unknown = getattr(config, "unknown", None)
    if isinstance(unknown, Mapping):
        dotted = f"{section}.{key}"
        if dotted in unknown:
            return unknown[dotted]
    return getattr(config, key, default)


def _as_int(value: Any, default: int) -> int:
    try:
        return int(value)
    except (TypeError, ValueError):
        return default


_TRUE_WORDS = ("true", "1", "yes", "on")
_FALSE_WORDS = ("false", "0", "no", "off")


def _coerce_bool(value: Any, key: str) -> bool:
    if isinstance(value, bool):
        return value
    text = str(value).strip().lower()
    if text in _TRUE_WORDS:
        return True
    if text in _FALSE_WORDS:
        return False
    raise ValueError("%s: expected true/false, got %r" % (key, value))


def _coerce_int(
    value: Any, key: str, *, minimum: int | None = None, maximum: int | None = None
) -> int:
    if isinstance(value, bool):
        raise ValueError("%s: expected an integer, got %r" % (key, value))
    try:
        number = int(value) if not isinstance(value, str) else int(value.strip())
    except (TypeError, ValueError):
        raise ValueError("%s: expected an integer, got %r" % (key, value)) from None
    if minimum is not None and number < minimum:
        raise ValueError("%s: must be >= %d, got %d" % (key, minimum, number))
    if maximum is not None and number > maximum:
        raise ValueError("%s: must be <= %d, got %d" % (key, maximum, number))
    return number


def _coerce_float(value: Any, key: str, *, positive: bool = False) -> float:
    if isinstance(value, bool):
        raise ValueError("%s: expected a number, got %r" % (key, value))
    try:
        number = float(value)
    except (TypeError, ValueError):
        raise ValueError("%s: expected a number, got %r" % (key, value)) from None
    if positive and number <= 0:
        raise ValueError("%s: must be > 0, got %r" % (key, value))
    return number


def _normalize_config_values(values: Any) -> dict[str, Any]:
    """Flat field values -> nested config patch (validated, fail-loud)."""
    if not isinstance(values, Mapping):
        raise ValueError(
            "config values must be a mapping, got %s" % type(values).__name__
        )
    ltm: dict[str, Any] = {}
    wm: dict[str, Any] = {}
    daemon: dict[str, Any] = {}
    extra: dict[str, Any] = {}
    for raw_key, raw_value in values.items():
        key = str(raw_key)
        if raw_value is None:
            continue  # clears are applied read-modify-write
        if key == "enabled_backends":
            if isinstance(raw_value, str):
                ltm[key] = [part.strip() for part in raw_value.split(",") if part.strip()]
            elif isinstance(raw_value, (list, tuple)):
                ltm[key] = [str(part).strip() for part in raw_value if str(part).strip()]
            else:
                raise ValueError(
                    "%s: expected a comma list, got %r" % (key, raw_value)
                )
        elif key == "backend":
            ltm[key] = str(raw_value).strip()
        elif key == "search_top_k":
            ltm[key] = _coerce_int(raw_value, key, minimum=1, maximum=32)
        elif key == "dock_retention_days":
            ltm[key] = _coerce_int(raw_value, key, minimum=-1)
        elif key == "fanout_timeout_s":
            ltm[key] = _coerce_float(raw_value, key)
        elif key == "prefetch_max_chars":
            ltm[key] = _coerce_int(raw_value, key, minimum=0)
        elif key.startswith("daemon."):
            sub = key.split(".", 1)[1]
            if sub == "enabled":
                daemon["enabled"] = _coerce_bool(raw_value, key)
            elif sub == "port":
                daemon["port"] = _coerce_int(raw_value, key, minimum=1, maximum=65535)
            elif sub == "timeout_s":
                daemon["timeout_s"] = _coerce_float(raw_value, key, positive=True)
            elif sub in ("url", "token"):
                daemon[sub] = str(raw_value).strip()
            else:
                daemon[sub] = raw_value
        elif key.startswith("wm."):
            sub = key.split(".", 1)[1]
            if sub == "enabled":
                wm["enabled"] = _coerce_bool(raw_value, key)
            elif sub in ("budget_tokens", "recall_limit"):
                wm[sub] = _coerce_int(raw_value, key, minimum=0)
            else:
                wm[sub] = raw_value
        elif key == "daemon" and isinstance(raw_value, Mapping):
            for sub, value in raw_value.items():
                daemon[str(sub)] = value
        elif key == "wm" and isinstance(raw_value, Mapping):
            for sub, value in raw_value.items():
                wm[str(sub)] = value
        elif key == "ltm" and isinstance(raw_value, Mapping):
            for sub, value in raw_value.items():
                ltm[str(sub)] = value
        else:
            extra[key] = raw_value
    patch: dict[str, Any] = dict(extra)
    if ltm:
        patch["ltm"] = ltm
    if wm:
        patch["wm"] = wm
    if daemon:
        patch["daemon"] = daemon
    return patch


def _clear_config_keys(home: Path, keys: list[str]) -> None:
    """Reset known keys to their defaults and drop unknown ones (read-modify-write)."""
    cfg = kernel_config.load_config(home)
    changed = False
    for dotted in keys:
        parts = dotted.split(".")
        if len(parts) == 2 and parts[0] in ("ltm", "wm"):
            section = getattr(cfg, parts[0], None)
            fields = (
                {field.name: field for field in dataclasses.fields(section)}
                if section is not None
                else {}
            )
            if parts[1] in fields:
                field = fields[parts[1]]
                if field.default is not dataclasses.MISSING:
                    setattr(section, parts[1], field.default)
                    changed = True
                    continue
        for key in list(cfg.unknown):
            if key == dotted or key.replace("\\.", ".") == dotted:
                cfg.unknown.pop(key, None)
                changed = True
    if changed:
        try:
            kernel_config.save_config(home, cfg)
        except Exception as exc:
            raise ValueError("config clear failed: %s" % exc) from exc


class SessionWmStore:
    """Per-session `WmOps` instances for the adapter (one WmOps per session key).

    The adapter owns the session working memory in every mode — embedded and
    daemon clients get the same recall/selection/maintenance behaviour — and
    provider + context engine share one store so both read the same pins.
    """

    def __init__(self, config: Any = None) -> None:
        self._config = config
        self._ops: dict[str, WmOps] = {}
        self._lock = threading.RLock()

    @property
    def config(self) -> Any:
        with self._lock:
            return self._config

    def configure(self, config: Any) -> None:
        """Use `config` for WmOps instances created from now on."""
        with self._lock:
            self._config = config

    def wm(self, session_id: str = "") -> WmOps | None:
        """The session's `WmOps`; `None` when the session id is missing.

        Fail-closed law (Ronny): no unambiguous session assignment ⇒ no
        pinboard. There is no shared empty-session bucket.
        """
        key = str(session_id or "").strip()
        if not key:
            return None
        with self._lock:
            ops = self._ops.get(key)
            if ops is None:
                ops = WmOps(self._config, scope=ScopeKey(session=key))
                self._ops[key] = ops
            return ops

    def forget(self, session_id: str = "") -> bool:
        """Drop one session's WM ops (fresh state on the next access).

        The dropped ops is `reset()` first: its epoch bumps so late recall
        results of the ended session can never publish on it.
        """
        key = str(session_id or "")
        with self._lock:
            ops = self._ops.pop(key, None)
        if ops is None:
            return False
        try:
            ops.reset()
        except Exception:
            pass
        return True

    def clear(self) -> None:
        with self._lock:
            self._ops.clear()

    @property
    def sessions(self) -> list[str]:
        with self._lock:
            return sorted(self._ops)


# ── host ABC binding (mixin first, contract second) ──────────────────────────


def _host_memory_abc() -> type:
    """The Hermes `MemoryProvider` ABC when the host tree is importable, else object."""
    try:  # Hermes import: adapter-only, guarded (hermes-less runs stay importable)
        from agent.memory_provider import MemoryProvider

        return MemoryProvider
    except Exception:
        return object


def bind_memory_provider(abc_base: type | None = None) -> type:
    """Build the provider class bound to `abc_base` (default: the host ABC).

    Mixin first, contract second: `_ProviderCore` supplies every member, the
    ABC adds the contract (an ABC-first listing would shadow implementations
    through the MRO).
    """
    base = _host_memory_abc() if abc_base is None else abc_base
    if base is None:
        base = object
    return type(
        "MemrackMemoryProvider",
        (_ProviderCore, base),
        {
            "__module__": __name__,
            "__doc__": "memrack Hermes MemoryProvider (provider bridge).",
        },
    )


def _make_client(home: Any, config: Any, session_id: str = "") -> Any:
    """Resolve + build the client through the plugin entry's mode resolution."""
    from memrack_hermes import build_client  # deferred: avoids the package import cycle

    return build_client(home, config, session_id=session_id)


# ── the provider core: every hook ────────────────────────────────────────────


class _ProviderCore:
    """Provider state + hook implementations (bound into the host ABC below)."""

    def __init__(
        self,
        config: Any = None,
        *,
        client: Any = None,
        store: SessionWmStore | None = None,
        home: Any = None,
    ) -> None:
        self._config = config
        self._client = client
        self._store = store if store is not None else SessionWmStore(config)
        self._hermes_home = Path(str(home)).expanduser() if home is not None else None
        self._session_id = ""
        self._agent_context: str | None = None
        self._registry: Any = None
        self._registry_key: Any = None
        self._pending: dict[str, str] = {}
        self._last_recall: dict[str, dict[str, Any]] = {}
        self._dispatched: dict[str, tuple[int, str]] = {}
        self._init_error: str | None = None
        self._closed = False
        self._lock = threading.RLock()

    # ── identity ──

    @property
    def name(self) -> str:
        return PROVIDER_NAME

    def is_available(self) -> bool:
        return self._init_error is None

    def unavailable_reason(self) -> str:
        return self._init_error or ""

    def identity_signature(self) -> dict[str, Any]:
        client = self._client
        return {
            "memrack.provider": PROVIDER_NAME,
            "memrack.version": memrack_core.__version__,
            "memrack.mode": str(getattr(client, "mode", "") or "unresolved"),
        }

    # ── lifecycle ──

    def initialize(self, session_id: str = "", **kwargs: Any) -> None:
        home = kwargs.get("hermes_home") or kwargs.get("home")
        self._session_id = str(session_id or self._session_id or "")
        if "agent_context" in kwargs:
            self._agent_context = kwargs.get("agent_context")
        if home is not None:
            self._hermes_home = Path(str(home)).expanduser()
        config = kwargs.get("config")
        if config is None:
            config = self._config
        if config is None and self._hermes_home is not None:
            try:
                config = kernel_config.load_config(self._hermes_home)
            except Exception as exc:
                self._init_error = (
                    f"config load failed: {type(exc).__name__}: {exc}"
                )
                return None
        if config is not None:
            self._config = config
            self._store.configure(config)
        if self._client is None:
            home_arg = (
                self._hermes_home
                if self._hermes_home is not None
                else kernel_paths.default_hermes_home()
            )
            try:
                self._client = _make_client(home_arg, self._config, self._session_id)
            except Exception as exc:
                self._init_error = (
                    f"client initialization failed: {type(exc).__name__}: {exc}"
                )
                self._client = None
        return None

    def shutdown(self) -> None:
        with self._lock:
            client = self._client
            self._closed = True
        if client is not None:
            closer = getattr(client, "close", None)
            if callable(closer):
                try:
                    closer()
                except Exception as exc:
                    _LOG.warning("memrack client close failed: %s: %s", type(exc).__name__, exc)
        self._store.clear()
        with self._lock:
            self._pending.clear()
            self._last_recall.clear()
            self._dispatched.clear()
            self._registry = None
            self._registry_key = None
        return None

    # ── small helpers ──

    def _session(self, session_id: Any = "") -> str:
        return str(session_id or self._session_id or "")

    def _wm(self, session_id: Any = "") -> WmOps | None:
        return self._store.wm(self._session(session_id))

    def _policy(self) -> SelectionPolicy:
        return SelectionPolicy.from_config(self._config)

    def _recall_limit(self) -> int:
        limit = _as_int(
            config_value(self._config, "wm", "recall_limit", _DEFAULT_RECALL_LIMIT),
            _DEFAULT_RECALL_LIMIT,
        )
        return max(1, min(limit, _MAX_RESULT_LIMIT))

    def _prefetch_max_chars(self) -> int:
        budget = _as_int(
            config_value(
                self._config, "ltm", "prefetch_max_chars", _DEFAULT_PREFETCH_MAX_CHARS
            ),
            _DEFAULT_PREFETCH_MAX_CHARS,
        )
        return budget if budget > 0 else _DEFAULT_PREFETCH_MAX_CHARS

    def _budget(self, text: str) -> str:
        budget = self._prefetch_max_chars()
        if budget and len(text) > budget:
            return "%s\n\n[+%d chars truncated (prefetch_max_chars)]" % (
                text[:budget],
                len(text) - budget,
            )
        return text

    def _search_fn(self, client: Any, limit: int):
        """Recall search closure over the client contract (touch=False, errors -> [])."""

        def search(query: str) -> list[dict[str, Any]]:
            request = SearchRequest(query=str(query or ""), limit=limit)
            try:
                answer = client.search(request, touch=False)
            except Exception:
                return []
            if not isinstance(answer, Mapping):
                return []
            results = answer.get("results")
            if not isinstance(results, list):
                return []
            return [dict(item) for item in results if isinstance(item, Mapping)]

        return search

    def _record_recall(
        self,
        session_id: str,
        *,
        query: str = "",
        result: Mapping[str, Any] | None = None,
        section: str = "",
        error: str | None = None,
    ) -> None:
        if result is not None:
            dispatched = result.get("dispatched")
            record = {
                "query": query,
                "hits": len(result.get("hits") or []),
                "selected": len(result.get("selected") or []),
                "stale": bool(result.get("stale")),
                "section_chars": len(section),
                "dispatched": (
                    len(dispatched) if isinstance(dispatched, Mapping) else 0
                ),
                "error": None,
            }
        else:
            record = {
                "query": query,
                "hits": 0,
                "selected": 0,
                "stale": False,
                "section_chars": 0,
                "dispatched": 0,
                "error": error,
            }
        with self._lock:
            self._last_recall[session_id] = record

    def _recall_candidates(self, client: Any) -> list[tuple[str, str]]:
        """Client-provided `(backend, mode)` candidates (empty on failure)."""
        getter = getattr(client, "recall_candidates", None)
        if not callable(getter):
            return []
        try:
            raw = getter()
        except Exception:
            return []
        out: list[tuple[str, str]] = []
        for pair in raw if isinstance(raw, (list, tuple)) else ():
            if isinstance(pair, (list, tuple)) and len(pair) == 2:
                out.append((str(pair[0]), str(pair[1])))
        return out

    def _prefetch_dispatched(
        self,
        client: Any,
        scheduler: Any,
        wm: WmOps,
        sid: str,
        text: str,
        limit: int,
    ) -> dict[str, Any]:
        """Dispatcher prefetch: one recall per (session, epoch, question)."""
        question = " ".join(str(text or "").split())
        key = (wm.epoch, question)
        with self._lock:
            already = bool(question) and self._dispatched.get(sid) == key
        if already:
            # Turn 2/3: no new search — render the current pinboard only.
            return automatic_recall_flow.run(
                None,
                wm,
                text,
                limit=limit,
                policy=self._policy(),
                search_fn=lambda query: [],
            )
        out = automatic_recall_flow.run(
            None,
            wm,
            text,
            limit=limit,
            policy=self._policy(),
            dispatcher=scheduler,
            candidates=self._recall_candidates(client),
        )
        if out.get("dispatched"):
            with self._lock:
                self._dispatched[sid] = key
        return out

    # ── recall hooks ──

    def prefetch(self, query: str, *, session_id: str = "") -> str:
        sid = self._session(session_id)
        text = str(query or "")
        if not text:
            with self._lock:
                text = self._pending.pop(sid, "")
        client = self._client
        if client is None:
            self._record_recall(
                sid,
                query=text,
                error=self._init_error or "memrack client is not initialized",
            )
            return ""
        limit = self._recall_limit()
        wm = self._store.wm(sid)
        if wm is None:
            self._record_recall(
                sid,
                query=text,
                error="no session id — working memory needs an unambiguous session",
            )
            return ""
        try:
            scheduler = getattr(client, "recall_scheduler", None)
            if scheduler is not None:
                out = self._prefetch_dispatched(
                    client, scheduler, wm, sid, text, limit
                )
            else:
                out = automatic_recall_flow.run(
                    None,
                    wm,
                    text,
                    limit=limit,
                    policy=self._policy(),
                    search_fn=self._search_fn(client, limit),
                )
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            _LOG.warning("memrack prefetch failed: %s", message)
            self._record_recall(sid, query=text, error=message)
            return ""
        section = str(out.get("section") or "")
        self._record_recall(
            sid,
            query=str(out.get("query") or text),
            result=out,
            section=section,
        )
        return self._budget(section)

    def queue_prefetch(self, query: str, *, session_id: str = "") -> None:
        sid = self._session(session_id)
        with self._lock:
            self._pending[sid] = str(query or "")
        return None

    def recall_status(self) -> dict[str, Any] | None:
        with self._lock:
            record = self._last_recall.get(self._session_id)
            return dict(record) if record is not None else None

    # ── turn / session hooks ──

    def sync_turn(
        self,
        user_content: str,
        assistant_content: str,
        *,
        session_id: str = "",
        messages: Any = None,
        turn_author: Any = None,
    ) -> dict[str, Any] | None:
        if not (user_content or assistant_content):
            return None
        sid = self._session(session_id)
        wm = self._store.wm(sid)
        if wm is None:
            return None
        try:
            wm.observe(str(user_content or ""))
            return maintenance_flow.run(wm, turn_result=None, ingest_fn=None)
        except Exception as exc:
            _LOG.warning("memrack sync_turn failed: %s: %s", type(exc).__name__, exc)
            return None

    def on_turn_start(
        self, turn_number: int, message: str, **kwargs: Any
    ) -> None:
        sid = self._session(kwargs.get("session_id") or "")
        wm = self._store.wm(sid)
        if wm is None:
            return None
        try:
            try:
                turn = int(turn_number) if turn_number is not None else None
            except (TypeError, ValueError):
                turn = None
            wm.observe(str(message or ""), turn=turn)
        except Exception as exc:
            _LOG.warning("memrack on_turn_start failed: %s: %s", type(exc).__name__, exc)
        return None

    def on_session_switch(
        self, new_session_id: str = "", **kwargs: Any
    ) -> None:
        old = self._session_id
        new = str(new_session_id or "")
        with self._lock:
            self._session_id = new
            self._registry = None
            self._registry_key = None
        if old and (old != new or kwargs.get("reset")):
            self._store.forget(old)
            with self._lock:
                self._pending.pop(old, None)
                self._last_recall.pop(old, None)
                self._dispatched.pop(old, None)
        elif kwargs.get("reset"):
            self._store.forget(new)
            with self._lock:
                self._pending.pop(new, None)
                self._last_recall.pop(new, None)
                self._dispatched.pop(new, None)
        return None

    def on_session_end(self, messages: Any = None, **kwargs: Any) -> None:
        sid = self._session_id
        try:
            if sid:
                self._store.forget(sid)
            with self._lock:
                self._pending.pop(sid, None)
                self._last_recall.pop(sid, None)
                self._dispatched.pop(sid, None)
        except Exception as exc:
            _LOG.warning("memrack on_session_end failed: %s: %s", type(exc).__name__, exc)
        return None

    def on_pre_compress(self, messages: Any = None, **kwargs: Any) -> str:
        wm = self._wm()
        if wm is None:
            return ""
        try:
            result = context_selection_flow.run(wm, self._policy())
        except Exception as exc:
            _LOG.warning(
                "memrack on_pre_compress failed: %s: %s", type(exc).__name__, exc
            )
            return ""
        return str(result.get("tail_block") or "")

    def on_delegation(self, task: Any = None, result: Any = None, **kwargs: Any) -> None:
        wm = self._wm()
        if wm is None:
            return None
        try:
            maintenance_flow.run(wm, turn_result=None, ingest_fn=None)
        except Exception as exc:
            _LOG.warning(
                "memrack on_delegation failed: %s: %s", type(exc).__name__, exc
            )
        return None

    # ── memory write mirror ──

    def on_memory_write(
        self,
        action: str,
        target: str,
        content: str,
        metadata: Any = None,
        **kwargs: Any,
    ) -> dict[str, Any]:
        context = kwargs.get("agent_context", self._agent_context)
        if str(context or "").strip().lower() in _MIRROR_SKIP_CONTEXTS:
            return {
                "status": "skipped",
                "reason": "agent_context=%s — the memory mirror is suppressed for "
                "automatic contexts" % context,
            }
        action_word = str(action or "").strip().lower()
        if action_word not in ("add", "replace"):
            return {
                "status": "skipped",
                "reason": "action %r has no core write path (facts are "
                "append-only — there is no remove surface)" % (action_word or action),
            }
        content_text = str(content or "").strip()
        if not content_text:
            return {"error": "content required"}
        client = self._client
        if client is None:
            return {
                "error": self._init_error or "memrack client is not initialized",
                "error_kind": "unavailable",
            }
        sid = self._session(kwargs.get("session_id") or "")
        if not sid and isinstance(metadata, Mapping):
            sid = str(metadata.get("session_id") or "")
        target_word = str(target or "memory").strip() or "memory"
        tags = ["builtin-memory", "mirror:%s" % target_word]
        try:
            out = client.write("explicit", content_text, tags=tags, session_id=sid)
        except Exception as exc:
            message = f"{type(exc).__name__}: {exc}"
            _LOG.warning("memrack memory mirror failed: %s", message)
            return {
                "error": "memory mirror failed: %s" % message,
                "error_kind": "hook_error",
            }
        return dict(out) if isinstance(out, Mapping) else {"result": out}

    # ── tools (one registry for every surface) ──

    def _registry_for(self) -> Any:
        client = self._client
        if client is None:
            raise RuntimeError(
                self._init_error or "memrack client is not initialized"
            )
        session = self._session_id
        home = str(self._hermes_home) if self._hermes_home is not None else None
        key = (id(client), session, home)
        with self._lock:
            if self._registry is not None and self._registry_key == key:
                return self._registry
            registry = tool_registry.builtin_registry(
                client,
                hermes_home=home,
                session_id=session,
                wm=self._store.wm(session),
            )
            self._registry = registry
            self._registry_key = key
            return registry

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        try:
            return self._registry_for().schemas()
        except Exception as exc:
            _LOG.warning(
                "memrack tool schemas unavailable: %s: %s", type(exc).__name__, exc
            )
            return []

    def handle_tool_call(self, tool_name: str, args: Any, **kwargs: Any) -> str:
        try:
            registry = self._registry_for()
        except Exception as exc:
            return json.dumps(
                {
                    "error": "memrack tools unavailable: %s: %s"
                    % (type(exc).__name__, exc),
                    "error_kind": "unavailable",
                },
                ensure_ascii=False,
            )
        payload = dict(args) if isinstance(args, Mapping) else {}
        try:
            return registry.render(tool_name, payload)
        except tool_registry.UnknownToolError as exc:
            return json.dumps(
                {
                    "error": str(exc),
                    "error_kind": "unknown_tool",
                    "known_tools": registry.names(),
                },
                ensure_ascii=False,
            )
        except Exception as exc:
            return json.dumps(
                {
                    "error": "tool %s failed: %s: %s"
                    % (tool_name, type(exc).__name__, exc),
                    "error_kind": "hook_error",
                },
                ensure_ascii=False,
            )

    # ── prompt block (static orientation, never recall content) ──

    def system_prompt_block(self) -> str:
        client = self._client
        if client is None:
            return ""
        try:
            status = client.status()
        except Exception as exc:
            _LOG.warning(
                "memrack system_prompt_block failed: %s: %s", type(exc).__name__, exc
            )
            return ""
        if not isinstance(status, Mapping):
            return ""
        mode = str(status.get("mode") or getattr(client, "mode", "") or "unknown")
        lines = ["memrack memory is active (mode: %s)." % mode]
        rack = status.get("rack")
        cards = rack.get("cards") if isinstance(rack, Mapping) else None
        if isinstance(cards, Mapping) and cards:
            lines.append(
                "memrack rack — pick write destinations deliberately in memrack_write:"
            )
            names = sorted(cards)
            for name in names[:8]:
                card = cards[name] if isinstance(cards[name], Mapping) else {}
                best = str(card.get("best_for") or "").strip()
                raw_modes = card.get("modes") or card.get("search_modes") or ()
                if isinstance(raw_modes, str):
                    raw_modes = (raw_modes,)
                mode_list = ",".join(str(m) for m in raw_modes if str(m)) or "none"
                extra = "" if card.get("write", True) else " | no atomic write"
                if card.get("built_in"):
                    extra += " (built-in)"
                lines.append(
                    "- %s: %s | search: %s%s" % (name, best, mode_list, extra)
                )
            if len(names) > 8:
                lines.append(
                    "- … +%d more backends — memrack_status" % (len(names) - 8)
                )
        try:
            wm = self._store.wm(self._session_id)
            if wm is None:
                lines.append(
                    "memrack working memory: off — no session id, no pinboard "
                    "(fail-closed)."
                )
            else:
                pins = wm.pinboard.size
                lines.append(
                    "memrack working memory: %d active pin(s); per-turn recall arrives "
                    "through prefetch." % pins
                )
        except Exception:
            pass
        return "\n".join(lines)

    # ── backup + config surface ──

    def _home_for_config(self, hermes_home: Any) -> Path:
        if hermes_home is not None:
            return Path(str(hermes_home)).expanduser()
        if self._hermes_home is not None:
            return self._hermes_home
        return kernel_paths.default_hermes_home()

    def backup_paths(self) -> list[str]:
        home = (
            self._hermes_home
            if self._hermes_home is not None
            else kernel_paths.default_hermes_home()
        )
        try:
            scope = kernel_paths.scope_paths(home)
        except Exception:
            return []
        out: list[str] = []
        for candidate in (scope.config_file, scope.memrack_db, scope.vec_db):
            try:
                if Path(candidate).is_file():
                    out.append(str(candidate))
            except OSError:
                continue
        return out

    def get_config_schema(self) -> list[dict[str, Any]]:
        return [dict(field) for field in _CONFIG_SCHEMA_FIELDS]

    def _apply_config(self, home: Path, values: Any) -> None:
        if not isinstance(values, Mapping):
            raise ValueError(
                "config values must be a mapping, got %s" % type(values).__name__
            )
        clears = [str(key) for key, value in values.items() if value is None]
        patch = _normalize_config_values(values)
        if patch:
            try:
                kernel_config.save_patch(home, patch)
            except ValueError as exc:
                raise ValueError(str(exc)) from exc
            except Exception as exc:
                raise ValueError("config save failed: %s" % exc) from exc
        if clears:
            _clear_config_keys(home, clears)
        return None

    def save_config(self, values: Any, hermes_home: Any) -> None:
        return self._apply_config(self._home_for_config(hermes_home), values)

    def read_config_fields(self, hermes_home: Any) -> dict[str, Any]:
        home = self._home_for_config(hermes_home)
        data: dict[str, Any] = {}
        try:
            data = kernel_config.load_config(home).as_dict()
        except Exception:
            data = {}
        ltm = data.get("ltm") if isinstance(data.get("ltm"), Mapping) else {}
        wm = data.get("wm") if isinstance(data.get("wm"), Mapping) else {}
        daemon = data.get("daemon") if isinstance(data.get("daemon"), Mapping) else {}
        values: dict[str, Any] = {}
        for key in (
            "enabled_backends",
            "backend",
            "search_top_k",
            "dock_retention_days",
            "fanout_timeout_s",
            "prefetch_max_chars",
        ):
            if key in ltm:
                value = ltm[key]
                if key == "enabled_backends" and isinstance(value, (list, tuple)):
                    value = ",".join(str(part) for part in value)
                values[key] = value
        for key, value in wm.items():
            values["wm.%s" % key] = value
        for key, value in daemon.items():
            values["daemon.%s" % key] = value
        for key, value in data.items():
            if isinstance(key, str) and "." in key and key not in values:
                values[key] = value
        placeholders = {field["key"]: field["default"] for field in _CONFIG_SCHEMA_FIELDS}
        return {"values": values, "placeholders": placeholders}

    def write_config_fields(self, values: Any, hermes_home: Any) -> None:
        return self._apply_config(self._home_for_config(hermes_home), values)


MemrackMemoryProvider = bind_memory_provider()
