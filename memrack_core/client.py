"""client.py — the MemoryClient contract, the two implementations and the one mode resolution.

One store owner rule (frozen): exactly one owner of the store. When a daemon is
healthy, `resolve` says `daemon` and the plugin only asks for the URL; the
daemon's own process is the only one that writes the store (its ingest worker
lives there). Embedded only when no daemon is configured. A configured but
unreachable daemon is reported honestly as `degraded` — never a silent fallback
to a second local store (split-brain).

Modes: `embedded` | `daemon` | `degraded`.

Mode resolution (`resolve(home, config=None, *, timeout=0.2)`) reads the daemon
section of the config (config file, mapping or Config object):

    daemon.enabled    bool   explicit on/off (off wins over url/port)
    daemon.url        str    base URL, e.g. http://127.0.0.1:8765
    daemon.port       int    loopback port when no url is given (default 8765)
    daemon.token      str    optional Bearer token for the daemon
    daemon.timeout_s  float  request timeout for the HTTP client (default 5.0)

`make_client(home, config)` maps the resolved mode to the client the caller
drives: daemon -> `DaemonMemoryClient`, degraded -> `DegradedMemoryClient`
(honest errors, no store touched), embedded -> `LocalMemoryClient` initialized
at `home`. The daemon HTTP wire contract lives in `DaemonMemoryClient`.
"""

from __future__ import annotations

import json
import threading
import urllib.error
import urllib.parse
import urllib.request
from abc import ABC, abstractmethod
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from memrack_core.flows import automatic_recall as automatic_recall_flow
from memrack_core.flows import context_selection as context_selection_flow
from memrack_core.flows import explicit_search as explicit_search_flow
from memrack_core.flows import maintenance as maintenance_flow
from memrack_core.flows.explicit_search import rack_parts
from memrack_core.kernel import config as kernel_config
from memrack_core.kernel import telemetry as kernel_telemetry
from memrack_core.kernel.contracts import ScopeKey, SearchAnswer, SearchRequest
from memrack_core.kernel.log import get_logger
from memrack_core.ltm import search_flow as ltm_search_flow
from memrack_core.ltm.rack import Rack
from memrack_core.ltm.registry import discover_backends
from memrack_core.ltm.write import write_fact
from memrack_core.wm.ops import WmOps
from memrack_core.wm.recall_scheduler import RecallScheduler

__all__ = [
    "MODE_DAEMON",
    "MODE_DEGRADED",
    "MODE_EMBEDDED",
    "DEFAULT_DAEMON_PORT",
    "DEFAULT_HEALTH_TIMEOUT_S",
    "DEFAULT_REQUEST_TIMEOUT_S",
    "ClientClosedError",
    "ClientError",
    "ClientHTTPError",
    "ClientUnavailableError",
    "DaemonMemoryClient",
    "DegradedMemoryClient",
    "LocalMemoryClient",
    "MemoryClient",
    "make_client",
    "resolve",
]

_LOG = get_logger("client")

MODE_EMBEDDED = "embedded"
MODE_DAEMON = "daemon"
MODE_DEGRADED = "degraded"

DEFAULT_DAEMON_PORT = 8765
DEFAULT_HEALTH_TIMEOUT_S = 0.2
DEFAULT_REQUEST_TIMEOUT_S = 5.0

_TRUTHY_WORDS = ("true", "1", "yes", "on")
_UNHEALTHY_STATUSES = ("down", "error", "degraded", "unhealthy", "failed", "starting")
_HEALTH_BODY_LIMIT = 65536

_DEFAULT_BUDGET_S = 2.0
_DEFAULT_MAX_WORKERS = 8

_NO_PROXY_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _truthy(value: Any) -> bool:
    if isinstance(value, bool):
        return value
    return str(value or "").strip().lower() in _TRUTHY_WORDS


def _is_loopback(url: str) -> bool:
    try:
        host = (urllib.parse.urlparse(url).hostname or "").lower()
    except ValueError:
        return False
    return host in ("127.0.0.1", "localhost", "::1")


def _open(request: urllib.request.Request, timeout: float) -> Any:
    """Open a request; loopback traffic bypasses any configured proxy."""
    if _is_loopback(request.full_url):
        return _NO_PROXY_OPENER.open(request, timeout=timeout)
    return urllib.request.urlopen(request, timeout=timeout)


def _section_mapping(config: Any, section: str) -> dict[str, Any]:
    """One config section as a plain dict (mapping-or-dataclass tolerant)."""
    if isinstance(config, Mapping):
        nested = config.get(section)
        return dict(nested) if isinstance(nested, Mapping) else {}
    holder = getattr(config, section, None)
    if holder is None:
        return {}
    if isinstance(holder, Mapping):
        return dict(holder)
    try:
        return dict(vars(holder))
    except TypeError:
        return {}


def _daemon_settings(config: Any) -> dict[str, Any] | None:
    """Daemon settings from a config mapping/Config object, None when not configured."""
    raw: dict[str, Any] = {}
    if isinstance(config, Mapping):
        nested = config.get("daemon")
        if isinstance(nested, Mapping):
            raw.update(nested)
        for key, value in config.items():
            if isinstance(key, str) and key.startswith("daemon."):
                raw.setdefault(key.split(".", 1)[1], value)
    elif config is not None:
        nested = getattr(config, "daemon", None)
        if isinstance(nested, Mapping):
            raw.update(nested)
        unknown = getattr(config, "unknown", None)
        if isinstance(unknown, Mapping):
            for key, value in unknown.items():
                if isinstance(key, str) and key.startswith("daemon."):
                    raw.setdefault(key.split(".", 1)[1], value)
    if not raw:
        return None
    if "enabled" in raw and not _truthy(raw.get("enabled")):
        return None
    if not (_truthy(raw.get("enabled")) or raw.get("url") or raw.get("port") is not None):
        return None
    return raw


def _daemon_url(settings: Mapping[str, Any]) -> str | None:
    """Base URL of the daemon: explicit `url`, else loopback default with `port`."""
    url = settings.get("url")
    if isinstance(url, str) and url.strip():
        return url.strip().rstrip("/")
    port = settings.get("port", DEFAULT_DAEMON_PORT)
    if isinstance(port, bool):
        return None
    try:
        port_number = int(port)
    except (TypeError, ValueError):
        return None
    if not (1 <= port_number <= 65535):
        return None
    return f"http://127.0.0.1:{port_number}"


def _health_ok(url: str, timeout: float) -> bool:
    """One loopback GET /health; any failure (or unhealthy body) answers False."""
    request = urllib.request.Request(f"{url}/health", headers={"Accept": "application/json"})
    try:
        with _open(request, timeout) as response:
            status = getattr(response, "status", None) or response.getcode()
            if status != 200:
                return False
            raw = response.read(_HEALTH_BODY_LIMIT)
    except Exception:
        return False
    text = raw.decode("utf-8", "replace").strip() if isinstance(raw, bytes) else str(raw or "")
    if not text:
        return True
    try:
        body = json.loads(text)
    except ValueError:
        return True  # a 200 with a non-JSON body is not a health verdict
    if not isinstance(body, Mapping):
        return True
    if "ok" in body and body.get("ok") is not True:
        return False
    status_word = str(body.get("status") or "").strip().lower()
    if status_word and status_word in _UNHEALTHY_STATUSES:
        return False
    return True


def resolve(
    home: Any,
    config: Any = None,
    *,
    timeout: float = DEFAULT_HEALTH_TIMEOUT_S,
) -> tuple[str, str | None]:
    """The one mode resolution: (mode, daemon_url).

    - No daemon configured -> ("embedded", None); no probe, no store touched.
    - Configured + healthy loopback GET /health -> ("daemon", url).
    - Configured but unreachable (or unhealthy) -> ("degraded", url) — honest,
      never a silent fallback to a second local store.
    """
    if config is None:
        config = kernel_config.load_config(home)
    settings = _daemon_settings(config)
    if settings is None:
        return (MODE_EMBEDDED, None)
    url = _daemon_url(settings)
    if url is None:
        return (MODE_DEGRADED, None)
    if _health_ok(url, timeout):
        return (MODE_DAEMON, url)
    return (MODE_DEGRADED, url)


class ClientError(RuntimeError):
    """Honest client failure (transport, protocol, closed client)."""

    kind = "client_error"

    def __init__(self, message: str, *, kind: str | None = None) -> None:
        super().__init__(message)
        if kind is not None:
            self.kind = kind


class ClientUnavailableError(ClientError):
    """The daemon (or its endpoint) cannot be reached: connection, timeout, DNS."""

    kind = "daemon_unavailable"


class ClientHTTPError(ClientError):
    """The daemon answered with a non-2xx HTTP status."""

    kind = "daemon_http_error"

    def __init__(self, message: str, *, status: int | None = None) -> None:
        super().__init__(message)
        self.status = status


class ClientClosedError(ClientError):
    """The client was closed; no further calls are accepted."""

    kind = "client_closed"


class MemoryClient(ABC):
    """The transport contract between adapters and the core (L3 runtime).

    One contract, two implementations: `LocalMemoryClient` runs the rack
    in-process (mode `embedded`), `DaemonMemoryClient` talks HTTP JSON to the
    daemon (mode `daemon`). `DegradedMemoryClient` keeps the contract honest
    when a configured daemon is not healthy.

    Result shapes are the kernel contracts: `search` -> SearchAnswer wire dict
    (full `ANSWER_FIELDS` shape in every case, errors as `error`/`error_kind`),
    `write` -> backend write result dict (`{"error": ...}` on failure),
    `ingest` -> the store owner's verbatim ingest answer (`status:
    ingested|queued`, `job_id`, `chunks_total/chunks_done`) or an honest error
    dict (`{"error": ..., "hint": ...}`), `get` -> the fact dict or None
    (failures raise ClientError — there is no error slot in its return type),
    `status` -> the status dict (mode, url, ok, error, error_kind, rack,
    telemetry, load_errors).
    """

    @property
    @abstractmethod
    def mode(self) -> str:
        """`embedded` | `daemon` | `degraded`."""

    @property
    @abstractmethod
    def url(self) -> str | None:
        """Daemon base URL when remote, None for the embedded client."""

    @abstractmethod
    def search(self, req: SearchRequest | Mapping[str, Any]) -> dict[str, Any]:
        """Explicit search -> SearchAnswer wire dict."""

    @abstractmethod
    def write(self, kind: str, content: str, **kw: Any) -> dict[str, Any]:
        """Write one atomic fact -> backend result dict or error dict."""

    @abstractmethod
    def ingest(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int | None = None,
        chunk_overlap: int | None = None,
        pages: int | None = None,
    ) -> dict[str, Any]:
        """Ingest one document into the vec corpus -> owner's answer or error dict.

        `source_ref` is mandatory and exactly ONE of `text`/`path` carries the
        document; `None` keyword arguments are omitted. The operation belongs to
        the store owner: embedded answers `status: ingested|queued` with
        `chunks_total/chunks_done` (and `job_id` when queued), the daemon
        queues a persistent job over `POST /v1/ingest`. `path` is resolved by
        the STORE OWNER — embedded: the host of this plugin; daemon: the host
        of the daemon (the path string is sent unchanged, never opened
        locally). Errors keep the tool-compatible shape `{"error", "hint"}`.
        """

    @abstractmethod
    def get(self, target: str, **kw: Any) -> dict[str, Any] | None:
        """Resolve one target -> the entry dict or None."""

    @abstractmethod
    def status(self) -> dict[str, Any]:
        """Client/rack status plus the telemetry snapshot."""

    @abstractmethod
    def close(self) -> None:
        """Release local resources (idempotent)."""

    # ── recall seam (non-abstract: the contract stays backward compatible) ──

    def search_backend(
        self,
        backend: str,
        mode: str,
        query: str,
        limit: int,
        *,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """One targeted (backend, mode) recall search, touch=False -> hits."""
        return []

    @property
    def recall_scheduler(self) -> RecallScheduler | None:
        """The client's process-wide recall scheduler (None when unavailable)."""
        return None

    def recall_candidates(self) -> list[tuple[str, str]]:
        """Recall candidate `(backend, mode)` pairs derived from the rack cards."""
        return []

    def _recall_job(
        self, backend: str, mode: str, query: str, limit: int, session_id: str
    ) -> list[dict[str, Any]]:
        """Scheduler run_job seam over `search_backend`."""
        return self.search_backend(
            backend, mode, query, limit, session_id=session_id
        )


_WRITE_KWARGS = ("tags", "backend", "session_id", "default_backend", "target_hint")

_INGEST_SOURCE_HINT = "text OR path carries the document itself"
_INGEST_DUAL_HINT = "pass the document as text or as a file path"


def _ingest_validation_error(
    source_ref: Any, text: Any, path: Any
) -> dict[str, Any] | None:
    """Shared ingest argument check -> tool-compatible error dict or None."""
    if not str(source_ref or "").strip():
        return {
            "error": "source_ref required (a stable reading reference, e.g. the "
            "wiki path or file path of the document)",
            "hint": _INGEST_SOURCE_HINT,
        }
    if (text is None) == (path is None):
        return {
            "error": "exactly ONE of text/path is required",
            "hint": _INGEST_DUAL_HINT,
        }
    return None


def _ingest_payload(
    source_ref: Any,
    *,
    text: Any,
    path: Any,
    chunk_chars: Any,
    chunk_overlap: Any,
    pages: Any = None,
) -> dict[str, Any]:
    """The wire payload: source_ref plus whichever options are not None."""
    payload: dict[str, Any] = {"source_ref": str(source_ref).strip()}
    if text is not None:
        payload["text"] = text
    if path is not None:
        payload["path"] = path
    if chunk_chars is not None:
        payload["chunk_chars"] = chunk_chars
    if chunk_overlap is not None:
        payload["chunk_overlap"] = chunk_overlap
    if pages is not None:
        payload["pages"] = pages
    return payload


def _candidates_from_cards(cards: Any) -> list[tuple[str, str]]:
    """(backend, mode) candidate pairs from a card table/rack snapshot."""
    if not isinstance(cards, Mapping):
        return []
    out: list[tuple[str, str]] = []
    for name in sorted(cards):
        card = cards[name]
        if isinstance(card, Mapping):
            raw_modes = card.get("modes") or card.get("search_modes") or ()
        else:
            raw_modes = getattr(card, "modes", None) or ()
        if isinstance(raw_modes, str):
            raw_modes = (raw_modes,)
        seen: dict[str, None] = {}
        for mode in raw_modes or ():
            text = str(mode)
            if text and text not in seen:
                seen[text] = None
                out.append((str(name), text))
    return out


def _scope_for_session(session_id: Any) -> ScopeKey:
    """ScopeKey carrying the session when it is a valid contract session."""
    if session_id:
        try:
            return ScopeKey(session=str(session_id))
        except Exception:
            return ScopeKey()
    return ScopeKey()


def _coerce_request(req: Any) -> SearchRequest:
    """A SearchRequest from a SearchRequest or a request mapping (validated)."""
    if isinstance(req, SearchRequest):
        return req
    if isinstance(req, Mapping):
        return SearchRequest.from_dict(req)
    raise TypeError(
        f"search requires a SearchRequest or mapping, got {type(req).__name__}"
    )


def _error_answer(
    req: SearchRequest, message: str, error_kind: str, hint: str | None = None
) -> dict[str, Any]:
    """Honest search error in the full answer shape (every contract field present)."""
    return SearchAnswer(
        query=req.query,
        mode=req.mode,
        backend=req.backend,
        error=message,
        error_kind=error_kind,
        hint=hint,
    ).as_dict()


def _status_payload(
    mode: str,
    url: str | None,
    *,
    ok: bool,
    error: str | None = None,
    error_kind: str | None = None,
    rack: Any = None,
    telemetry: Any = None,
    load_errors: list[Any] | None = None,
) -> dict[str, Any]:
    return {
        "mode": mode,
        "url": url,
        "ok": ok,
        "error": error,
        "error_kind": error_kind,
        "rack": rack,
        "telemetry": telemetry,
        "load_errors": list(load_errors or []),
    }


def _token_of(settings: Mapping[str, Any]) -> str | None:
    token = settings.get("token")
    if isinstance(token, str) and token.strip():
        return token.strip()
    return None


def _request_timeout_of(settings: Mapping[str, Any]) -> float:
    raw = settings.get("timeout_s")
    if raw is None:
        return DEFAULT_REQUEST_TIMEOUT_S
    if isinstance(raw, bool):
        return DEFAULT_REQUEST_TIMEOUT_S
    try:
        value = float(raw)
    except (TypeError, ValueError):
        return DEFAULT_REQUEST_TIMEOUT_S
    return value if value > 0 else DEFAULT_REQUEST_TIMEOUT_S


class DaemonMemoryClient(MemoryClient):
    """HTTP JSON client for a memrack daemon (mode `daemon`).

    Wire contract (the daemon implements it; this client is the one caller):

    - `POST /v1/search`  body = `SearchRequest.as_dict()` (plus `"touch": false`
      when a caller asks for a heat-free search); answer = `SearchAnswer.as_dict()`
    - `POST /v1/write`   body = `{"kind", "content", ...write kwargs}`
      (`tags`, `backend`, `session_id`, `default_backend`, `target_hint`);
      answer = the backend write result dict
    - `POST /v1/ingest`  body = `{"source_ref", "text"|"path", "chunk_chars",
      "chunk_overlap"}` (None options omitted); answer = the queued job dict
      (`status: queued`, `job_id`, `chunks_total/chunks_done`); `path` is
      resolved on the DAEMON host (sent unchanged, never opened locally)
    - `POST /v1/get`     body = `{"target"[, "backend"]}`; answer = the entry
      object or JSON `null`
    - `GET  /v1/status`  answer = a status object (mode/url/ok/rack/telemetry)

    `Authorization: Bearer <token>` is sent only when a token is configured.
    No local store is ever opened here. Failures are honest: `search` answers
    the full SearchAnswer shape with `error`/`error_kind`, `write` answers
    `{"error", "error_kind"}`, `status` answers `ok=False` with the error, and
    `get` raises (`ClientError` family) because its return type has no error
    slot. Non-http(s) base URLs are rejected before any socket is touched.
    """

    def __init__(
        self,
        base_url: str,
        *,
        token: str | None = None,
        timeout: float = DEFAULT_REQUEST_TIMEOUT_S,
        config: Any = None,
    ) -> None:
        if not isinstance(base_url, str) or not base_url.strip():
            raise ValueError("daemon client needs a base_url")
        self._base_url = base_url.strip().rstrip("/")
        self._token = token if isinstance(token, str) and token.strip() else None
        self._timeout = float(timeout)
        self._config = config
        self._closed = False
        self._scheduler = RecallScheduler(config, run_job=self._recall_job)

    @property
    def mode(self) -> str:
        return MODE_DAEMON

    @property
    def url(self) -> str:
        return self._base_url

    @property
    def recall_scheduler(self) -> RecallScheduler:
        return self._scheduler

    def search_backend(
        self,
        backend: str,
        mode: str,
        query: str,
        limit: int,
        *,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """Targeted `/v1/search` with backend+mode+limit and `touch: false`."""
        self._check_open()
        request = SearchRequest(
            query=str(query or ""),
            mode=str(mode),
            backend=str(backend),
            limit=limit,
            scope=_scope_for_session(session_id),
        )
        payload = request.as_dict()
        payload["touch"] = False
        try:
            answer = self._request_json("POST", "/v1/search", payload)
        except ClientError:
            return []
        if not isinstance(answer, Mapping):
            return []
        results = answer.get("results")
        if not isinstance(results, list):
            return []
        return [dict(hit) for hit in results if isinstance(hit, Mapping)]

    def recall_candidates(self) -> list[tuple[str, str]]:
        """Candidate pairs from the daemon's rack card table (empty on failure)."""
        try:
            status = self.status()
        except Exception:
            return []
        rack = status.get("rack") if isinstance(status, Mapping) else None
        cards = rack.get("cards") if isinstance(rack, Mapping) else None
        return _candidates_from_cards(cards)

    def _check_open(self) -> None:
        if self._closed:
            raise ClientClosedError("daemon client is closed")

    def _request_json(self, method: str, path: str, payload: Any = None) -> Any:
        self._check_open()
        url = f"{self._base_url}{path}"
        try:
            parsed = urllib.parse.urlparse(url)
        except ValueError as exc:
            raise ClientError(
                f"invalid daemon URL {self._base_url!r}: {exc}", kind="daemon_bad_url"
            ) from None
        if parsed.scheme.lower() not in ("http", "https") or not parsed.netloc:
            raise ClientError(
                f"unsupported daemon URL {self._base_url!r} (http/https only)",
                kind="daemon_bad_url",
            )
        body = None if payload is None else json.dumps(payload).encode("utf-8")
        headers = {"Accept": "application/json"}
        if body is not None:
            headers["Content-Type"] = "application/json"
        if self._token:
            headers["Authorization"] = f"Bearer {self._token}"
        try:
            request = urllib.request.Request(
                url, data=body, headers=headers, method=method
            )
        except ValueError as exc:
            raise ClientError(
                f"invalid daemon URL {self._base_url!r}: {exc}", kind="daemon_bad_url"
            ) from None
        try:
            with _open(request, self._timeout) as response:
                raw = response.read()
        except urllib.error.HTTPError as exc:
            detail = ""
            try:
                detail = exc.read(2048).decode("utf-8", "replace").strip()
            except Exception:
                detail = ""
            message = f"daemon {method} {path} failed: HTTP {exc.code}"
            if detail:
                message += f" ({detail[:200]})"
            raise ClientHTTPError(message, status=exc.code) from None
        except (urllib.error.URLError, TimeoutError, OSError) as exc:
            reason = getattr(exc, "reason", exc)
            raise ClientUnavailableError(
                f"daemon {method} {path} unreachable: {type(exc).__name__}: {reason}"
            ) from None
        except ValueError as exc:
            raise ClientError(
                f"daemon {method} {path} invalid URL: {exc}", kind="daemon_bad_url"
            ) from None
        text = raw.decode("utf-8", "replace").strip() if raw else ""
        if not text:
            return None
        try:
            return json.loads(text)
        except ValueError as exc:
            raise ClientError(
                f"daemon {method} {path} answered invalid JSON: {exc}",
                kind="daemon_bad_response",
            ) from None

    def search(
        self,
        req: SearchRequest | Mapping[str, Any],
        *,
        touch: bool = True,
    ) -> dict[str, Any]:
        """Search over the daemon -> SearchAnswer wire dict (honest error on failure)."""
        request = _coerce_request(req)
        self._check_open()
        payload = request.as_dict()
        if touch is not True:
            payload["touch"] = bool(touch)
        try:
            answer = self._request_json("POST", "/v1/search", payload)
        except ClientError as exc:
            return _error_answer(request, str(exc), exc.kind)
        if not isinstance(answer, Mapping):
            return _error_answer(
                request,
                "daemon /v1/search answered a non-object body",
                "daemon_bad_response",
            )
        return SearchAnswer.from_dict(answer).as_dict()

    def write(self, kind: str, content: str, **kw: Any) -> dict[str, Any]:
        """Write one atomic fact through the daemon -> backend result/error dict."""
        unknown = sorted(set(kw) - set(_WRITE_KWARGS))
        if unknown:
            raise TypeError(f"unexpected write keyword argument(s): {', '.join(unknown)}")
        self._check_open()
        payload: dict[str, Any] = {"kind": kind, "content": content}
        payload.update(kw)
        try:
            result = self._request_json("POST", "/v1/write", payload)
        except ClientError as exc:
            return {"error": str(exc), "error_kind": exc.kind}
        if not isinstance(result, Mapping):
            return {
                "error": "daemon /v1/write answered a non-object body",
                "error_kind": "daemon_bad_response",
            }
        return dict(result)

    def ingest(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int | None = None,
        chunk_overlap: int | None = None,
        pages: int | None = None,
    ) -> dict[str, Any]:
        """Queue one ingest job on the daemon (`POST /v1/ingest`, 202 + job answer).

        The daemon is the store owner: it resolves `path` on ITS host (the path
        string is sent unchanged and never opened locally) and its ingest worker
        owns the job. The answer is the daemon's queued job dict verbatim
        (`status: queued`, `job_id`, `chunks_total/chunks_done`, `queue_len`).
        `pages` is not persisted by the daemon ingest queue (`_INGEST_FIELDS`),
        so it refuses honestly instead of silently dropping it. HTTP/transport
        failures answer an honest error dict (`error`, `error_kind`, `hint`).
        """
        self._check_open()
        invalid = _ingest_validation_error(source_ref, text, path)
        if invalid is not None:
            return invalid
        if pages is not None:
            return {
                "error": "pages is only supported in embedded mode",
                "hint": "the daemon ingest queue does not persist pages — drop "
                "the pages argument or run the plugin embedded",
            }
        payload = _ingest_payload(
            source_ref,
            text=text,
            path=path,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
        )
        try:
            result = self._request_json("POST", "/v1/ingest", payload)
        except ClientError as exc:
            return {
                "error": str(exc),
                "error_kind": exc.kind,
                "hint": "the daemon is the store owner — the ingest job was not "
                "accepted; nothing was written locally",
            }
        if not isinstance(result, Mapping):
            return {
                "error": "daemon /v1/ingest answered a non-object body",
                "error_kind": "daemon_bad_response",
            }
        return dict(result)

    def get(self, target: str, *, backend: str | None = None) -> dict[str, Any] | None:
        """Resolve one target through the daemon; failures raise (no silent None)."""
        self._check_open()
        payload: dict[str, Any] = {"target": target}
        if backend is not None:
            payload["backend"] = backend
        result = self._request_json("POST", "/v1/get", payload)
        if result is None:
            return None
        if not isinstance(result, Mapping):
            raise ClientError(
                "daemon /v1/get answered a non-object body",
                kind="daemon_bad_response",
            )
        return dict(result)

    def status(self) -> dict[str, Any]:
        """Daemon status (rack + telemetry) stamped with mode/url."""
        self._check_open()
        try:
            data = self._request_json("GET", "/v1/status")
        except ClientError as exc:
            return _status_payload(
                MODE_DAEMON, self._base_url, ok=False, error=str(exc), error_kind=exc.kind
            )
        if not isinstance(data, Mapping):
            return _status_payload(
                MODE_DAEMON,
                self._base_url,
                ok=False,
                error="daemon /v1/status answered a non-object body",
                error_kind="daemon_bad_response",
            )
        out = _status_payload(
            MODE_DAEMON,
            self._base_url,
            ok=bool(data.get("ok", True)),
            error=data.get("error"),
            error_kind=data.get("error_kind"),
            rack=data.get("rack"),
            telemetry=data.get("telemetry"),
            load_errors=(
                data.get("load_errors")
                if isinstance(data.get("load_errors"), list)
                else []
            ),
        )
        for key, value in data.items():
            out.setdefault(key, value)
        return out

    def close(self) -> None:
        """Stop the recall scheduler, mark closed (later calls raise ClientClosedError)."""
        self._closed = True
        self._scheduler.close()


class DegradedMemoryClient(MemoryClient):
    """Honest client when a daemon is configured but not healthy (mode `degraded`).

    It never opens a store and never falls back: every call answers the honest
    error (`search` -> full SearchAnswer shape with `error_kind="degraded"`,
    `write` -> error dict, `get` -> raises ClientUnavailableError, `status` ->
    `ok=False`).
    """

    _ERROR_KIND = "degraded"
    _HINT = (
        "the daemon is configured but not healthy — start it (or remove the "
        "daemon config to run embedded); one store owner, no silent local fallback"
    )

    def __init__(self, url: str | None, *, reason: str | None = None) -> None:
        self._url = url
        self._reason = reason or (
            f"daemon at {url or '<unconfigured>'} is configured but not reachable"
        )

    @property
    def mode(self) -> str:
        return MODE_DEGRADED

    @property
    def url(self) -> str | None:
        return self._url

    def search(
        self, req: SearchRequest | Mapping[str, Any], **kw: Any
    ) -> dict[str, Any]:
        request = _coerce_request(req)
        return _error_answer(request, self._reason, self._ERROR_KIND, hint=self._HINT)

    def write(self, kind: str, content: str, **kw: Any) -> dict[str, Any]:
        return {"error": self._reason, "error_kind": self._ERROR_KIND, "hint": self._HINT}

    def ingest(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int | None = None,
        chunk_overlap: int | None = None,
        pages: int | None = None,
    ) -> dict[str, Any]:
        """Honest error: the configured daemon is unreachable, no local fallback.

        Never an ersatz local write: the store owner (the daemon) is down, so an
        embedded vec ingest here would open a second store (split-brain).
        """
        return {"error": self._reason, "error_kind": self._ERROR_KIND, "hint": self._HINT}

    def get(self, target: str, **kw: Any) -> dict[str, Any] | None:
        raise ClientUnavailableError(self._reason)

    def status(self) -> dict[str, Any]:
        return _status_payload(
            MODE_DEGRADED,
            self._url,
            ok=False,
            error=self._reason,
            error_kind=self._ERROR_KIND,
        )

    def close(self) -> None:
        return None


class LocalMemoryClient(MemoryClient):
    """Embedded client: the rack in this process (mode `embedded`).

    This is the only client that owns the store. `initialize(home, config)`
    discovers the backends (`ltm.registry.discover_backends`: docked manifests
    plus the enabled built-ins), initializes each one at `home` with the ltm
    config as its provider config, and builds the `Rack` (whose cards come from
    `card_for_backend`). From there:

    - `search` -> `flows.explicit_search.run` (capability routing, fan-out,
      RRF, answer wire dict),
    - `write` -> `ltm.write.write_fact` (backend-free routing through the
      cards; the configured ltm default backend is forwarded),
    - `get` -> the backend `get` of each rack member (first non-None answer),
    - `status` -> rack status + the kernel telemetry snapshot,
    - WM stays embedded: `wm(session_id)` hands out one `WmOps` per session and
      `recall` / `select_context` / `maintenance` drive the WM flows.

    Backend initialize failures are never hidden: the backend is dropped and
    the failure is reported in `status()["load_errors"]`.
    """

    def __init__(self, *, session_id: str = "", config: Any = None) -> None:
        self._session_id = str(session_id or "")
        self._config = config
        self._rack: Rack | None = None
        self._load_errors: list[dict[str, str]] = []
        self._wm: dict[str, WmOps] = {}
        self._wm_lock = threading.RLock()
        self._closed = False
        self._scheduler: RecallScheduler | None = None

    @property
    def mode(self) -> str:
        return MODE_EMBEDDED

    @property
    def url(self) -> None:
        return None

    @property
    def recall_scheduler(self) -> RecallScheduler | None:
        return self._scheduler

    def search_backend(
        self,
        backend: str,
        mode: str,
        query: str,
        limit: int,
        *,
        session_id: str = "",
    ) -> list[dict[str, Any]]:
        """Targeted explicit search through the rack (touch=False) -> hits."""
        rack = self.rack
        backends, cards = rack_parts(rack)
        request = SearchRequest(
            query=str(query or ""),
            mode=str(mode),
            backend=str(backend),
            limit=limit,
            scope=_scope_for_session(session_id),
        )
        answer = ltm_search_flow.explicit_search(
            backends, cards, request, touch=False
        )
        results = answer.get("results") if isinstance(answer, Mapping) else None
        if not isinstance(results, list):
            return []
        return [dict(hit) for hit in results if isinstance(hit, Mapping)]

    def recall_candidates(self) -> list[tuple[str, str]]:
        """Candidate pairs from the embedded rack card table."""
        self._require_ready()
        rack = self.rack
        _backends, cards = rack_parts(rack)
        return _candidates_from_cards(cards)

    @property
    def rack(self) -> Rack:
        """The in-process rack (initialize() must have run)."""
        self._require_ready()
        assert self._rack is not None
        return self._rack

    @property
    def load_errors(self) -> list[dict[str, str]]:
        return [dict(entry) for entry in self._load_errors]

    def _require_ready(self) -> None:
        if self._closed:
            raise ClientClosedError("embedded client is closed")
        if self._rack is None:
            raise ClientError(
                "embedded client is not initialized — call initialize(home, config) first",
                kind="client_uninitialized",
            )

    def initialize(
        self, home: Any, config: Any = None, *, session_id: str | None = None
    ) -> "LocalMemoryClient":
        """Discover + initialize the backends at `home` and build the rack."""
        if self._closed:
            raise ClientClosedError("embedded client is closed")
        if self._rack is not None:
            raise ClientError(
                "embedded client is already initialized", kind="client_initialized"
            )
        home_path = Path(home)
        if config is None:
            config = kernel_config.load_config(home_path)
        if session_id is not None:
            self._session_id = str(session_id)
        self._config = config
        ltm_section = _section_mapping(config, "ltm")
        enabled = ltm_section.get("enabled_backends")
        enabled_builtins = (
            tuple(enabled) if isinstance(enabled, (list, tuple)) else ("base-db",)
        )
        backends, load_errors = discover_backends(
            hermes_home=str(home_path), enabled_builtins=enabled_builtins
        )
        errors = [dict(entry) for entry in load_errors]
        ready: dict[str, Any] = {}
        for name in sorted(backends):
            backend = backends[name]
            initializer = getattr(backend, "initialize", None)
            if callable(initializer):
                try:
                    initializer(
                        session_id=self._session_id,
                        hermes_home=str(home_path),
                        provider_config=ltm_section,
                    )
                except Exception as exc:
                    errors.append(
                        {
                            "file": name,
                            "error": f"initialize failed: {type(exc).__name__}: {exc}",
                        }
                    )
                    continue
            ready[name] = backend
        self._load_errors = errors
        self._rack = Rack(ready)
        self._scheduler = RecallScheduler(config, run_job=self._recall_job)
        return self

    def search(
        self,
        req: SearchRequest | Mapping[str, Any],
        *,
        budget_s: float = _DEFAULT_BUDGET_S,
        max_workers: int = _DEFAULT_MAX_WORKERS,
        touch: bool = True,
    ) -> dict[str, Any]:
        """Explicit search over the rack through the explicit-search flow."""
        rack = self.rack
        request = _coerce_request(req)
        return explicit_search_flow.run(
            rack, request, budget_s=budget_s, max_workers=max_workers, touch=touch
        )

    def write(self, kind: str, content: str, **kw: Any) -> dict[str, Any]:
        """Write one atomic fact: `ltm.write.write_fact` over the rack snapshot."""
        rack = self.rack
        unknown = sorted(set(kw) - set(_WRITE_KWARGS))
        if unknown:
            raise TypeError(f"unexpected write keyword argument(s): {', '.join(unknown)}")
        backends, cards = rack_parts(rack)
        kwargs = dict(kw)
        if "default_backend" not in kwargs:
            default_backend = _section_mapping(self._config, "ltm").get("backend")
            if isinstance(default_backend, str) and default_backend.strip():
                kwargs["default_backend"] = default_backend.strip()
        return write_fact(backends, cards, kind=kind, content=content, **kwargs)

    def ingest(
        self,
        source_ref: str,
        *,
        text: str | None = None,
        path: str | None = None,
        chunk_chars: int | None = None,
        chunk_overlap: int | None = None,
        pages: int | None = None,
    ) -> dict[str, Any]:
        """Ingest one document into the embedded vec corpus (this process owns the store).

        The vec backend is taken from THIS client's rack and `path` is resolved
        on THIS host (the embedded store owner = the plugin host). The answer is
        the backend's verbatim answer — `status: ingested` with
        `chunks_total == chunks_done` when the import finished, `status: queued`
        with `job_id` when the ingest worker took the job — or an honest error
        dict (`{"error", "hint"}`): no vec backend in the rack, invalid
        arguments, or an engine failure (`vec ingest failed: ...`).
        """
        rack = self.rack
        backends, _cards = rack_parts(rack)
        invalid = _ingest_validation_error(source_ref, text, path)
        if invalid is not None:
            return invalid
        engine = backends.get("vec")
        if engine is None or not callable(getattr(engine, "add_source", None)):
            return {
                "error": "the vec backend is not in the rack (toggle 'vec_in_rack' "
                "on in the memrack config)",
                "hint": "memrack_status shows the cards",
            }
        payload = _ingest_payload(
            source_ref,
            text=text,
            path=path,
            chunk_chars=chunk_chars,
            chunk_overlap=chunk_overlap,
            pages=pages,
        )
        try:
            out = engine.add_source(**payload)
        except Exception as exc:
            return {
                "error": f"vec ingest failed: {type(exc).__name__}: {exc}",
                "source_ref": payload.get("source_ref"),
            }
        if isinstance(out, Mapping):
            return dict(out)
        return {"result": out}

    def get(self, target: str, *, backend: str | None = None) -> dict[str, Any] | None:
        """Resolve one target through the backend `get` (first non-None answer)."""
        rack = self.rack
        backends, _cards = rack_parts(rack)
        if backend is not None:
            if backend not in backends:
                raise ValueError(f"unknown backend {backend!r}")
            candidates = [backend]
        else:
            candidates = sorted(backends)
        for name in candidates:
            getter = getattr(backends[name], "get", None)
            if not callable(getter):
                continue
            result = getter(target)
            if result is not None:
                return dict(result)
        return None

    def status(self) -> dict[str, Any]:
        """Embedded status: rack inventory plus the kernel telemetry snapshot."""
        rack = self.rack
        return _status_payload(
            MODE_EMBEDDED,
            None,
            ok=True,
            rack=rack.status(),
            telemetry=kernel_telemetry.snapshot(),
            load_errors=list(self._load_errors),
        )

    def wm(self, session_id: str = "") -> WmOps:
        """The session's `WmOps` (one instance per session, created lazily).

        Fail-closed law: without an explicit session id there is no working
        memory — an unattributed session must never share a pinboard bucket.
        """
        self._require_ready()
        key = str(session_id or "").strip()
        if not key:
            raise ClientError(
                "working memory needs an explicit session_id — no pinboard "
                "without an unambiguous session assignment",
                kind="session_required",
            )
        with self._wm_lock:
            ops = self._wm.get(key)
            if ops is None:
                scope = ScopeKey(session=key) if key else None
                ops = WmOps(self._config, scope=scope)
                self._wm[key] = ops
            return ops

    def recall(
        self,
        query: str = "",
        *,
        session_id: str = "",
        limit: int = 5,
        policy: Any = None,
    ) -> dict[str, Any]:
        """Automatic recall for one session (automatic-recall flow)."""
        self._require_ready()
        assert self._rack is not None
        return automatic_recall_flow.run(
            self._rack, self.wm(session_id), query, limit=limit, policy=policy
        )

    def select_context(self, *, session_id: str = "", policy: Any = None) -> dict[str, Any]:
        """Context selection for one session (context-selection flow)."""
        self._require_ready()
        return context_selection_flow.run(self.wm(session_id), policy)

    def maintenance(
        self,
        *,
        session_id: str = "",
        turn_result: Any = None,
        ingest_fn: Any = None,
    ) -> dict[str, Any]:
        """One finished turn's maintenance (maintenance flow)."""
        self._require_ready()
        return maintenance_flow.run(
            self.wm(session_id), turn_result=turn_result, ingest_fn=ingest_fn
        )

    def close(self) -> None:
        """Shut the recall scheduler and every backend down (idempotent)."""
        if self._closed:
            return
        self._closed = True
        scheduler = self._scheduler
        if scheduler is not None:
            try:
                scheduler.close()
            except Exception as exc:
                _LOG.warning(
                    "recall scheduler close failed: %s: %s", type(exc).__name__, exc
                )
        rack = self._rack
        if rack is None:
            return
        backends, _cards = rack_parts(rack)
        for name, backend in sorted(backends.items()):
            shutdown = getattr(backend, "shutdown", None)
            if not callable(shutdown):
                continue
            try:
                shutdown()
            except Exception as exc:
                _LOG.warning(
                    "backend %s shutdown failed: %s: %s", name, type(exc).__name__, exc
                )


def make_client(
    home: Any,
    config: Any = None,
    *,
    session_id: str = "",
    timeout: float = DEFAULT_HEALTH_TIMEOUT_S,
) -> MemoryClient:
    """Build the client the resolved mode asks for.

    `daemon` -> DaemonMemoryClient against the resolved URL; `degraded` ->
    DegradedMemoryClient (honest errors, no store touched); `embedded` ->
    LocalMemoryClient initialized at `home` (the only mode that owns the store).
    """
    if config is None:
        config = kernel_config.load_config(home)
    mode, url = resolve(home, config, timeout=timeout)
    settings = _daemon_settings(config) or {}
    if mode == MODE_DAEMON:
        return DaemonMemoryClient(
            url,
            token=_token_of(settings),
            timeout=_request_timeout_of(settings),
            config=config,
        )
    if mode == MODE_DEGRADED:
        return DegradedMemoryClient(url)
    client = LocalMemoryClient(session_id=session_id)
    return client.initialize(home, config)
