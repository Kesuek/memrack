"""context_engine.py — the Hermes ContextEngine plugin (Form A, passive-additive).

Form A keeps compaction with the built-in compressor and adds memrack's two
duties around it:

- `compress()` / `should_compress()` delegate to the built-in
  `ContextCompressor` (built LAZILY in `update_model` — through the host's
  `stock_compressor()` when offered, else the lifted `ContextCompressor`
  import). Without a built-in the engine degrades honestly: `should_compress`
  compares against its own threshold and `compress` returns the messages
  unchanged (fail-open — the host never breaks).
- `select_context(request_messages, ...)` is the content rail: it reads the
  SAME per-session working memory the provider's `prefetch()` fills
  (`flows.context_selection.run`, tail block with budget) and appends the
  block as one tail message, leaving the prefix byte-identical (prompt-cache
  friendly). If the block is already present in the request (the provider's
  prefetch rail injected it), the engine returns `None` — **no double
  injection**: one content source, delivered by exactly one rail per request.
- `on_turn_complete(messages, usage)` drives `flows.maintenance.run`
  (decay tick + optional injected ingest trigger) and folds the usage buckets
  (incl. cache read/write tokens) into the status.
- `clone_for_agent()` is cheap: the client and the session WM store are
  shared; the clone gets its own token/budget state, lock and lazy compressor.

Thread-safe: one RLock guards token/budget state; the shared client and WM
store are themselves thread-safe. Every hook is fail-open: errors are logged
and yield `None` / the unchanged list, never an exception into the host.

Import law: the host `ContextEngine` ABC and the built-in compressor import
are the adapter's own (guarded/lazy); `memrack_core` stays Hermes-free.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Mapping
from typing import Any

from memrack_core.flows import context_selection as context_selection_flow
from memrack_core.flows import maintenance as maintenance_flow
from memrack_core.kernel.contracts import SelectionPolicy
from memrack_core.kernel.log import get_logger

from .provider import SessionWmStore

__all__ = [
    "ENGINE_NAME",
    "MemrackContextEngine",
    "bind_context_engine",
]

ENGINE_NAME = "memrack"

_LOG = get_logger("memrack_hermes.context_engine")

_BLOCK_OPEN = "<memrack-context>"
_BLOCK_CLOSE = "</memrack-context>"

_BUDGET_FIELDS = (
    "last_prompt_tokens",
    "last_completion_tokens",
    "last_total_tokens",
    "threshold_tokens",
    "context_length",
    "compression_count",
)


def _int_or_zero(value: Any) -> int:
    try:
        return int(value or 0)
    except (TypeError, ValueError):
        return 0


def _message_text(message: Any) -> str:
    """Text content of one OpenAI-style message (str or content-part list)."""
    content = (
        message.get("content") if isinstance(message, Mapping) else getattr(message, "content", None)
    )
    if isinstance(content, str):
        return content
    if isinstance(content, (list, tuple)):
        parts: list[str] = []
        for part in content:
            if isinstance(part, Mapping):
                parts.append(str(part.get("text") or part.get("content") or ""))
            elif isinstance(part, str):
                parts.append(part)
        return "\n".join(parts)
    return ""


def _stock_compressor_factory():
    """Lazy Hermes import: the built-in `ContextCompressor` (Form A target)."""
    from agent.context_compressor import ContextCompressor

    return ContextCompressor


def _host_context_abc() -> type:
    """The Hermes `ContextEngine` ABC when the host tree is importable, else object."""
    try:  # Hermes import: adapter-only, guarded
        from agent.context_engine import ContextEngine

        return ContextEngine
    except Exception:
        return object


def bind_context_engine(abc_base: type | None = None) -> type:
    """Build the engine class bound to `abc_base` (default: the host ABC)."""
    base = _host_context_abc() if abc_base is None else abc_base
    if base is None:
        base = object
    return type(
        "MemrackContextEngine",
        (_EngineCore, base),
        {
            "__module__": __name__,
            "__doc__": "memrack Hermes ContextEngine (Form A: built-in compaction + WM selection).",
        },
    )


class _EngineCore:
    """Engine state + methods (bound into the host ABC below)."""

    threshold_percent: float = 0.75
    protect_first_n: int = 3
    protect_last_n: int = 6
    emit_automatic_compaction_status: bool = True

    def __init__(
        self,
        client: Any = None,
        *,
        store: SessionWmStore | None = None,
        config: Any = None,
        home: Any = None,
        session_id: str = "",
        ingest_fn: Any = None,
        builtin: Any = None,
    ) -> None:
        self._client = client
        self._config = config
        self._home = home
        self._session_id = str(session_id or "")
        self._store = store if store is not None else SessionWmStore(config)
        self._ingest_fn = ingest_fn
        self._builtin = builtin
        self._host: Any = None
        self._lock = threading.RLock()
        self.last_prompt_tokens = 0
        self.last_completion_tokens = 0
        self.last_total_tokens = 0
        self.threshold_tokens = 0
        self.context_length = 0
        self.compression_count = 0
        self.model = ""
        self.base_url = ""
        self._api_key = ""
        self.provider = ""
        self.api_mode = ""
        self.model_thresholds: dict[str, float] = {}
        self.cache_read_tokens = 0
        self.cache_write_tokens = 0
        self._selections = 0
        self._last_tail_block = ""

    # ── identity ──

    @property
    def name(self) -> str:
        return ENGINE_NAME

    # ── host binding ──

    def bind_host(self, host: Any) -> None:
        self._host = host
        return None

    # ── Form A: compaction delegation to the built-in compressor ──

    def _ensure_builtin(self) -> Any:
        with self._lock:
            if self._builtin is not None:
                return self._builtin
        built = None
        host = self._host
        host_factory = getattr(host, "stock_compressor", None) if host is not None else None
        if callable(host_factory):
            try:
                built = host_factory()
            except Exception as exc:
                _LOG.warning(
                    "memrack host stock_compressor failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                built = None
        if built is None:
            try:
                ctor = _stock_compressor_factory()
            except Exception:
                ctor = None
            if ctor is not None:
                try:
                    built = ctor(
                        model=self.model,
                        threshold_percent=self.threshold_percent,
                        protect_first_n=self.protect_first_n,
                        protect_last_n=self.protect_last_n,
                        base_url=self.base_url,
                        api_key=self._api_key,
                        provider=self.provider,
                        api_mode=self.api_mode,
                    )
                except Exception as exc:
                    _LOG.warning(
                        "memrack stock compressor unavailable: %s: %s",
                        type(exc).__name__,
                        exc,
                    )
                    built = None
        with self._lock:
            if self._builtin is None:
                self._builtin = built
            return self._builtin

    def _sync_from_builtin(self, built: Any) -> None:
        with self._lock:
            for field in _BUDGET_FIELDS:
                value = getattr(built, field, None)
                if isinstance(value, int) and not isinstance(value, bool):
                    setattr(self, field, value)

    def update_model(
        self,
        model: str,
        context_length: int,
        base_url: str = "",
        api_key: str = "",
        provider: str = "",
        api_mode: str = "",
    ) -> None:
        """Model switch: recompute the threshold and build the built-in lazily."""
        with self._lock:
            self.model = str(model or "")
            self.base_url = str(base_url or "")
            self._api_key = str(api_key or "")
            self.provider = str(provider or "")
            self.api_mode = str(api_mode or "")
            self.context_length = _int_or_zero(context_length)
            percent = self.threshold_percent
            if not isinstance(percent, (int, float)) or not 0 < percent <= 1:
                percent = 0.75
            self.threshold_tokens = int(self.context_length * percent)
        built = self._ensure_builtin()
        updater = getattr(built, "update_model", None) if built is not None else None
        if callable(updater):
            try:
                updater(
                    model=self.model,
                    context_length=self.context_length,
                    base_url=self.base_url,
                    api_key=self._api_key,
                    provider=self.provider,
                    api_mode=self.api_mode,
                )
            except TypeError:
                try:
                    updater(model=self.model, context_length=self.context_length)
                except Exception:
                    pass
            except Exception as exc:
                _LOG.warning(
                    "memrack builtin update_model failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        return None

    def update_from_response(self, usage: dict[str, Any]) -> None:
        if not isinstance(usage, Mapping):
            return None
        prompt = usage.get("prompt_tokens", usage.get("input_tokens", 0))
        completion = usage.get("completion_tokens", usage.get("output_tokens", 0))
        total = usage.get("total_tokens")
        with self._lock:
            self.last_prompt_tokens = _int_or_zero(prompt)
            self.last_completion_tokens = _int_or_zero(completion)
            self.last_total_tokens = _int_or_zero(
                total
                if total is not None
                else self.last_prompt_tokens + self.last_completion_tokens
            )
            if "cache_read_tokens" in usage:
                self.cache_read_tokens = _int_or_zero(usage.get("cache_read_tokens"))
            if "cache_write_tokens" in usage:
                self.cache_write_tokens = _int_or_zero(usage.get("cache_write_tokens"))
            built = self._builtin
        forward = getattr(built, "update_from_response", None) if built is not None else None
        if callable(forward):
            try:
                forward(dict(usage))
            except Exception as exc:
                _LOG.warning(
                    "memrack builtin update_from_response failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        return None

    def should_compress(self, prompt_tokens: int | None = None) -> bool:
        built = self._builtin
        delegate = getattr(built, "should_compress", None) if built is not None else None
        if callable(delegate):
            try:
                return bool(delegate(prompt_tokens))
            except Exception as exc:
                _LOG.warning(
                    "memrack builtin should_compress failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
        tokens = self.last_prompt_tokens if prompt_tokens is None else prompt_tokens
        tokens = _int_or_zero(tokens)
        threshold = _int_or_zero(self.threshold_tokens)
        return bool(threshold > 0 and tokens >= threshold)

    def compress(
        self,
        messages: list[dict[str, Any]],
        current_tokens: int | None = None,
        focus_topic: str | None = None,
        force: bool = False,
        memory_context: str = "",
    ) -> list[dict[str, Any]]:
        ordered = list(messages or [])
        built = self._builtin
        delegate = getattr(built, "compress", None) if built is not None else None
        if callable(delegate):
            try:
                out = delegate(
                    ordered,
                    current_tokens=current_tokens,
                    focus_topic=focus_topic,
                    force=force,
                    memory_context=memory_context,
                )
            except Exception as exc:
                _LOG.warning(
                    "memrack builtin compress failed: %s: %s",
                    type(exc).__name__,
                    exc,
                )
                out = None
            if isinstance(out, list):
                self._sync_from_builtin(built)
                return out
        return ordered  # fail-open: unchanged messages

    # ── select_context: tail block from the shared session WM ──

    def _policy(self, budget_tokens: Any = 0) -> SelectionPolicy:
        config = self._config if self._config is not None else self._store.config
        policy = SelectionPolicy.from_config(config)
        try:
            budget = int(budget_tokens or 0)
        except (TypeError, ValueError):
            budget = 0
        if budget > 0:
            data = policy.as_dict()
            data["budget_tokens"] = budget
            policy = SelectionPolicy.from_dict(data)
        return policy

    def select_context(
        self,
        request_messages: list[dict[str, Any]],
        *,
        conversation_messages: list[dict[str, Any]] | None = None,
        incoming_message: dict[str, Any] | None = None,
        budget_tokens: int = 0,
    ) -> list[dict[str, Any]] | None:
        wm = self._store.wm(self._session_id)
        if wm is None:
            return None
        try:
            result = context_selection_flow.run(wm, self._policy(budget_tokens))
        except Exception as exc:
            _LOG.warning(
                "memrack select_context failed: %s: %s", type(exc).__name__, exc
            )
            return None
        block = str(result.get("tail_block") or "")
        with self._lock:
            self._last_tail_block = block
            self._selections += 1
        needle = block.strip()
        if not needle:
            return None
        messages = list(request_messages or [])
        for message in messages:
            if needle in _message_text(message):
                # the provider's prefetch rail already delivered this block
                return None
        note = {
            "role": "system",
            "content": "%s\n%s\n%s" % (_BLOCK_OPEN, needle, _BLOCK_CLOSE),
        }
        return messages + [note]

    # ── on_turn_complete: observe / ingest via maintenance ──

    def on_turn_complete(
        self,
        messages: list[dict[str, Any]],
        usage: dict[str, Any] | None = None,
        **kwargs: Any,
    ) -> None:
        if isinstance(usage, Mapping):
            try:
                self.update_from_response(usage)
            except Exception:
                pass
        wm = self._store.wm(self._session_id)
        if wm is None:
            return None
        try:
            maintenance_flow.run(wm, turn_result=None, ingest_fn=self._ingest_fn)
        except Exception as exc:
            _LOG.warning(
                "memrack on_turn_complete failed: %s: %s", type(exc).__name__, exc
            )
        return None

    # ── session hooks ──

    def on_session_start(self, session_id: str, **kwargs: Any) -> None:
        with self._lock:
            self._session_id = str(session_id or self._session_id or "")
        return None

    def on_session_end(
        self, session_id: str, messages: list[dict[str, Any]] | None = None
    ) -> None:
        sid = str(session_id or self._session_id or "")
        if sid:
            self._store.forget(sid)
        return None

    def on_session_reset(self) -> None:
        with self._lock:
            self.last_prompt_tokens = 0
            self.last_completion_tokens = 0
            self.last_total_tokens = 0
            self.compression_count = 0
            self._selections = 0
            self._last_tail_block = ""
            sid = self._session_id
        if sid:
            self._store.forget(sid)
        return None

    # ── status / tools / clone ──

    def get_status(self) -> dict[str, Any]:
        with self._lock:
            last_prompt = max(_int_or_zero(self.last_prompt_tokens), 0)
            context_length = _int_or_zero(self.context_length)
            out: dict[str, Any] = {
                "last_prompt_tokens": last_prompt,
                "threshold_tokens": _int_or_zero(self.threshold_tokens),
                "context_length": context_length,
                "usage_percent": (
                    min(100, last_prompt / context_length * 100)
                    if context_length
                    else 0
                ),
                "compression_count": _int_or_zero(self.compression_count),
                "engine": ENGINE_NAME,
                "builtin": self._builtin is not None,
                "cache_read_tokens": _int_or_zero(self.cache_read_tokens),
                "cache_write_tokens": _int_or_zero(self.cache_write_tokens),
                "selections": self._selections,
                "last_tail_block_chars": len(self._last_tail_block),
                "session_id": self._session_id,
            }
            client = self._client
        out["mode"] = str(getattr(client, "mode", "") or "")
        try:
            wm = self._store.wm(self._session_id)
            out["wm_pins"] = wm.pinboard.size if wm is not None else 0
            out["wm_enabled"] = wm is not None
        except Exception:
            out["wm_pins"] = 0
            out["wm_enabled"] = False
        return out

    def get_tool_schemas(self) -> list[dict[str, Any]]:
        """The provider owns the tool surface; the engine adds no second one."""
        return []

    def handle_tool_call(self, name: str, args: dict[str, Any], **kwargs: Any) -> str:
        return json.dumps(
            {
                "error": "unknown context engine tool: %s" % name,
                "error_kind": "unknown_tool",
            },
            ensure_ascii=False,
        )

    def clone_for_agent(self) -> Any:
        with self._lock:
            clone = self.__class__(
                self._client,
                store=self._store,
                config=self._config,
                home=self._home,
                session_id=self._session_id,
                ingest_fn=self._ingest_fn,
            )
            clone._host = self._host
            clone.model = self.model
            clone.base_url = self.base_url
            clone._api_key = self._api_key
            clone.provider = self.provider
            clone.api_mode = self.api_mode
            clone.model_thresholds = dict(self.model_thresholds)
            clone.threshold_percent = self.threshold_percent
            clone.protect_first_n = self.protect_first_n
            clone.protect_last_n = self.protect_last_n
            clone.emit_automatic_compaction_status = self.emit_automatic_compaction_status
            for field in _BUDGET_FIELDS:
                setattr(clone, field, getattr(self, field))
            clone.cache_read_tokens = self.cache_read_tokens
            clone.cache_write_tokens = self.cache_write_tokens
            clone._selections = self._selections
            clone._last_tail_block = self._last_tail_block
        return clone


MemrackContextEngine = bind_context_engine()
