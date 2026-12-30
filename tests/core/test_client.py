"""tests/core/test_client.py — the MemoryClient contract and the mode resolution."""

import http.server
import json
import threading
import time
from pathlib import Path

import pytest

from memrack_core.client import (
    MODE_DAEMON,
    MODE_DEGRADED,
    MODE_EMBEDDED,
    ClientClosedError,
    ClientError,
    ClientHTTPError,
    ClientUnavailableError,
    DaemonMemoryClient,
    DegradedMemoryClient,
    resolve,
)
from memrack_core.kernel.contracts import ANSWER_FIELDS, SearchRequest


class _Handler(http.server.BaseHTTPRequestHandler):
    """Route table driven stub: `(method, path)` -> callable(body, headers) -> (status, payload)."""

    routes: dict = {}
    requests: list = []

    def log_message(self, format, *args):  # noqa: A002 - silence test server
        return None

    def _handle(self, method):
        length = int(self.headers.get("Content-Length") or 0)
        raw = self.rfile.read(length) if length else b""
        body = json.loads(raw.decode("utf-8")) if raw else None
        headers = {key.lower(): value for key, value in self.headers.items()}
        self.requests.append({"method": method, "path": self.path, "body": body, "headers": headers})
        route = self.routes.get((method, self.path))
        if route is None:
            self._respond(404, {"error": "not found"})
            return
        try:
            status, payload = route(body, headers)
        except Exception as exc:  # pragma: no cover - stub bug path
            self._respond(500, {"error": f"{type(exc).__name__}: {exc}"})
            return
        self._respond(status, payload)

    def _respond(self, status, payload):
        data = json.dumps(payload).encode("utf-8")
        try:
            self.send_response(status)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
        except (BrokenPipeError, ConnectionResetError):
            return None  # the client hung up (timeout test) — expected

    def do_GET(self):
        self._handle("GET")

    def do_POST(self):
        self._handle("POST")


class _QuietServer(http.server.ThreadingHTTPServer):
    """Threaded stub server: a client hanging up mid-response is not an error."""

    def handle_error(self, request, client_address):
        return None


class _Stub:
    """Threaded loopback HTTP stub for the daemon endpoints."""

    def __init__(self, routes=None):
        self.routes = dict(routes or {})
        self.requests: list = []
        handler = type(
            "_BoundHandler", (_Handler,), {"routes": self.routes, "requests": self.requests}
        )
        self.server = _QuietServer(("127.0.0.1", 0), handler)
        self.port = self.server.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}"
        self.thread = threading.Thread(
            target=self.server.serve_forever, kwargs={"poll_interval": 0.02}, daemon=True
        )
        self.thread.start()

    def stop(self):
        self.server.shutdown()
        self.server.server_close()
        self.thread.join(timeout=10)


def _health_ok(_body, _headers):
    return 200, {"status": "ok", "ok": True}


def _closed_port_url():
    """A loopback URL nobody listens on (bind, read the port, close again)."""
    import socket

    sock = socket.socket()
    sock.bind(("127.0.0.1", 0))
    port = sock.getsockname()[1]
    sock.close()
    return f"http://127.0.0.1:{port}"


# --- resolve: the one mode resolution ----------------------------------------


def test_resolve_without_daemon_config_is_embedded(tmp_path):
    assert resolve(tmp_path, {}) == ("embedded", None)
    assert resolve(tmp_path, None) == ("embedded", None)


def test_resolve_ignores_config_without_daemon_section(tmp_path):
    config = {"ltm": {"enabled_backends": ["base-db"]}, "wm": {"enabled": True}}
    assert resolve(tmp_path, config) == ("embedded", None)


def test_resolve_healthy_daemon_is_daemon(tmp_path):
    stub = _Stub({("GET", "/health"): _health_ok})
    try:
        mode, url = resolve(tmp_path, {"daemon": {"url": stub.url}})
        assert (mode, url) == ("daemon", stub.url)
    finally:
        stub.stop()


def test_resolve_explicitly_disabled_daemon_is_embedded(tmp_path):
    stub = _Stub({("GET", "/health"): _health_ok})
    try:
        config = {"daemon": {"enabled": False, "url": stub.url}}
        assert resolve(tmp_path, config) == ("embedded", None)
    finally:
        stub.stop()


def test_resolve_default_url_from_port(tmp_path):
    stub = _Stub({("GET", "/health"): _health_ok})
    try:
        config = {"daemon": {"enabled": True, "port": stub.port}}
        assert resolve(tmp_path, config) == ("daemon", f"http://127.0.0.1:{stub.port}")
    finally:
        stub.stop()


def test_resolve_configured_but_unreachable_is_degraded(tmp_path):
    url = _closed_port_url()
    assert resolve(tmp_path, {"daemon": {"url": url}}) == ("degraded", url)


def test_resolve_unhealthy_health_body_is_degraded(tmp_path):
    stub = _Stub({("GET", "/health"): lambda _b, _h: (200, {"ok": False, "status": "degraded"})})
    try:
        assert resolve(tmp_path, {"daemon": {"url": stub.url}}) == ("degraded", stub.url)
    finally:
        stub.stop()


def test_resolve_health_endpoint_500_is_degraded(tmp_path):
    stub = _Stub({("GET", "/health"): lambda _b, _h: (500, {"error": "boom"})})
    try:
        assert resolve(tmp_path, {"daemon": {"url": stub.url}}) == ("degraded", stub.url)
    finally:
        stub.stop()


def test_resolve_timeout_is_short(tmp_path):
    def slow(_body, _headers):
        time.sleep(1.0)
        return 200, {"status": "ok"}

    stub = _Stub({("GET", "/health"): slow})
    try:
        started = time.monotonic()
        mode, url = resolve(tmp_path, {"daemon": {"url": stub.url}}, timeout=0.05)
        elapsed = time.monotonic() - started
        assert (mode, url) == ("degraded", stub.url)
        assert elapsed < 1.0, f"health probe took {elapsed:.2f}s (timeout not honoured)"
    finally:
        stub.stop()


def test_resolve_reads_daemon_section_from_config_file(tmp_path):
    config_dir = tmp_path / "memrack"
    config_dir.mkdir(parents=True)
    stub = _Stub({("GET", "/health"): _health_ok})
    try:
        (config_dir / "config.json").write_text(
            json.dumps({"schema": 1, "daemon": {"url": stub.url}}), encoding="utf-8"
        )
        assert resolve(tmp_path, None) == ("daemon", stub.url)
    finally:
        stub.stop()


def test_resolve_reads_daemon_section_from_config_dataclass(tmp_path):
    from memrack_core.kernel import config as kernel_config

    stub = _Stub({("GET", "/health"): _health_ok})
    try:
        kernel_config.save_patch(tmp_path, {"daemon": {"url": stub.url}})
        cfg = kernel_config.load_config(tmp_path)
        assert resolve(tmp_path, cfg) == ("daemon", stub.url)
    finally:
        stub.stop()


def test_resolve_dotted_daemon_keys_in_mapping(tmp_path):
    url = _closed_port_url()
    assert resolve(tmp_path, {"daemon.url": url}) == ("degraded", url)


# --- DaemonMemoryClient: HTTP JSON against a loopback stub -------------------


def _answer_dict(query="Relay Port", mode="fts"):
    from memrack_core.kernel.contracts import Hit, SearchAnswer

    hit = Hit(
        backend="base-db",
        kind="fact",
        id=1,
        content="the relay listens on port 9000",
        target="base-db:1",
        ts="2026-11-06T01:25:16.123456Z",
    )
    return SearchAnswer(query=query, mode=mode, results=[hit]).as_dict()


def _daemon_stub():
    search_route = lambda body, headers: (  # noqa: E731
        200,
        _answer_dict(query=body["query"], mode=body["mode"]),
    )
    write_route = lambda body, headers: (  # noqa: E731
        200,
        {
            "status": "stored",
            "id": 7,
            "target": "base-db:7",
            "ts": "2026-12-28T04:00:00.000000Z",
        },
    )
    get_route = lambda body, headers: (  # noqa: E731
        200,
        {"target": body["target"], "kind": "fact", "content": "about the relay"},
    )
    status_route = lambda body, headers: (  # noqa: E731
        200,
        {
            "status": "ok",
            "rack": {"backends": ["base-db"], "cards": {}, "counts": {"backends": 1}},
            "telemetry": {"schema": 1, "counters": {}, "gauges": {}, "timers": {}},
        },
    )
    return _Stub(
        {
            ("POST", "/v1/search"): search_route,
            ("POST", "/v1/write"): write_route,
            ("POST", "/v1/get"): get_route,
            ("GET", "/v1/status"): status_route,
        }
    )


def test_daemon_client_search_roundtrip():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        assert client.mode == MODE_DAEMON
        assert client.url == stub.url
        answer = client.search(SearchRequest(query="Relay Port", mode="fts", limit=4))
        assert set(answer) == set(ANSWER_FIELDS)
        assert answer["query"] == "Relay Port"
        assert answer["error"] is None
        assert [hit["target"] for hit in answer["results"]] == ["base-db:1"]
        sent = stub.requests[-1]
        assert (sent["method"], sent["path"]) == ("POST", "/v1/search")
        assert sent["body"]["query"] == "Relay Port"
        assert sent["body"]["limit"] == 4
    finally:
        stub.stop()


def test_daemon_client_search_accepts_request_mapping():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        answer = client.search({"query": "Relay Port", "mode": "fts"})
        assert answer["error"] is None
        assert stub.requests[-1]["body"]["mode"] == "fts"
    finally:
        stub.stop()


def test_daemon_client_write_roundtrip():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        result = client.write("explicit", "the relay listens on port 9000", tags=["relay"])
        assert result["status"] == "stored"
        assert result["target"] == "base-db:7"
        sent = stub.requests[-1]
        assert (sent["method"], sent["path"]) == ("POST", "/v1/write")
        assert sent["body"] == {
            "kind": "explicit",
            "content": "the relay listens on port 9000",
            "tags": ["relay"],
        }
    finally:
        stub.stop()


def test_daemon_client_write_rejects_unknown_kwarg():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        with pytest.raises(TypeError):
            client.write("explicit", "text", nonsense=True)
    finally:
        stub.stop()


def test_daemon_client_get_roundtrip_and_null_answer():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        got = client.get("base-db:1")
        assert got == {"target": "base-db:1", "kind": "fact", "content": "about the relay"}
        assert stub.requests[-1]["body"] == {"target": "base-db:1"}
    finally:
        stub.stop()

    null_stub = _Stub({("POST", "/v1/get"): lambda body, headers: (200, None)})
    try:
        client = DaemonMemoryClient(null_stub.url)
        assert client.get("base-db:404") is None
    finally:
        null_stub.stop()


def test_daemon_client_status_roundtrip():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        status = client.status()
        assert status["mode"] == MODE_DAEMON
        assert status["url"] == stub.url
        assert status["ok"] is True
        assert status["rack"]["counts"]["backends"] == 1
        assert status["telemetry"]["schema"] == 1
        assert stub.requests[-1]["method"] == "GET"
    finally:
        stub.stop()


def test_daemon_client_sends_bearer_token_only_when_configured():
    stub = _daemon_stub()
    try:
        DaemonMemoryClient(stub.url, token="s3cret-token").search(
            SearchRequest(query="Relay Port", mode="fts")
        )
        assert stub.requests[-1]["headers"]["authorization"] == "Bearer s3cret-token"
        DaemonMemoryClient(stub.url).search(SearchRequest(query="Relay Port", mode="fts"))
        assert "authorization" not in stub.requests[-1]["headers"]
    finally:
        stub.stop()


def test_daemon_client_500_returns_honest_error_answer():
    stub = _Stub({("POST", "/v1/search"): lambda body, headers: (500, {"error": "boom"})})
    try:
        client = DaemonMemoryClient(stub.url)
        answer = client.search(SearchRequest(query="Relay Port", mode="fts"))
        assert set(answer) == set(ANSWER_FIELDS)
        assert answer["error"] is not None and "500" in answer["error"]
        assert answer["error_kind"] == "daemon_http_error"
        assert answer["results"] == []
    finally:
        stub.stop()


def test_daemon_client_write_500_returns_error_dict():
    stub = _Stub({("POST", "/v1/write"): lambda body, headers: (500, {"error": "boom"})})
    try:
        client = DaemonMemoryClient(stub.url)
        result = client.write("explicit", "the relay listens on port 9000")
        assert "stored" not in result
        assert "error" in result and "500" in result["error"]
        assert result["error_kind"] == "daemon_http_error"
    finally:
        stub.stop()


def test_daemon_client_get_500_raises_client_error():
    stub = _Stub({("POST", "/v1/get"): lambda body, headers: (500, {"error": "boom"})})
    try:
        client = DaemonMemoryClient(stub.url)
        with pytest.raises(ClientHTTPError) as excinfo:
            client.get("base-db:1")
        assert excinfo.value.status == 500
        assert isinstance(excinfo.value, ClientError)
    finally:
        stub.stop()


def test_daemon_client_timeout_is_honest_error():
    def slow(_body, _headers):
        time.sleep(1.0)
        return 200, _answer_dict()

    stub = _Stub({("POST", "/v1/search"): slow})
    try:
        client = DaemonMemoryClient(stub.url, timeout=0.05)
        started = time.monotonic()
        answer = client.search(SearchRequest(query="Relay Port", mode="fts"))
        elapsed = time.monotonic() - started
        assert set(answer) == set(ANSWER_FIELDS)
        assert answer["error"] is not None
        assert answer["error_kind"] == "daemon_unavailable"
        assert elapsed < 1.0, f"client timeout not honoured ({elapsed:.2f}s)"
    finally:
        stub.stop()


def test_daemon_client_unreachable_status_and_get():
    url = _closed_port_url()
    client = DaemonMemoryClient(url, timeout=0.1)
    status = client.status()
    assert status["mode"] == MODE_DAEMON
    assert status["ok"] is False
    assert status["error_kind"] == "daemon_unavailable"
    assert status["rack"] is None
    with pytest.raises(ClientUnavailableError):
        client.get("base-db:1")


def test_daemon_client_rejects_non_http_scheme(tmp_path):
    secret = tmp_path / "secret.txt"
    secret.write_text("do not read", encoding="utf-8")
    client = DaemonMemoryClient(f"file://{secret}")
    answer = client.search(SearchRequest(query="x", mode="fts"))
    assert answer["error"] is not None
    assert "do not read" not in json.dumps(answer)
    with pytest.raises(ClientError):
        client.get("base-db:1")


def test_daemon_client_non_mapping_answer_is_honest_error():
    stub = _Stub({("POST", "/v1/search"): lambda body, headers: (200, "not a mapping")})
    try:
        answer = DaemonMemoryClient(stub.url).search(SearchRequest(query="x", mode="fts"))
        assert set(answer) == set(ANSWER_FIELDS)
        assert answer["error"] is not None
        assert answer["error_kind"] == "daemon_bad_response"
    finally:
        stub.stop()


def test_daemon_client_close_blocks_further_calls():
    stub = _daemon_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        client.close()
        client.close()  # idempotent
        with pytest.raises(ClientError):
            client.search(SearchRequest(query="Relay Port", mode="fts"))
        with pytest.raises(ClientError):
            client.get("base-db:1")
    finally:
        stub.stop()


# --- DegradedMemoryClient: honest, never a silent local store ---------------


def test_degraded_client_search_is_honest_error_answer():
    client = DegradedMemoryClient("http://127.0.0.1:8765")
    assert client.mode == MODE_DEGRADED
    assert client.url == "http://127.0.0.1:8765"
    answer = client.search(SearchRequest(query="Relay Port", mode="fts"))
    assert set(answer) == set(ANSWER_FIELDS)
    assert answer["error"] is not None
    assert answer["error_kind"] == "degraded"
    assert answer["results"] == []
    assert "local" not in (answer["results"] or [])
    assert answer["hint"]


def test_degraded_client_write_get_status_are_honest():
    client = DegradedMemoryClient("http://127.0.0.1:8765")
    result = client.write("explicit", "the relay listens on port 9000")
    assert "error" in result and result["error_kind"] == "degraded"
    with pytest.raises(ClientUnavailableError):
        client.get("base-db:1")
    status = client.status()
    assert status["mode"] == MODE_DEGRADED
    assert status["ok"] is False
    assert status["error_kind"] == "degraded"
    assert status["rack"] is None
    client.close()


# --- make_client: the mode-to-client mapping ---------------------------------


def test_make_client_daemon_mode():
    from memrack_core.client import make_client

    stub = _Stub(
        {
            ("GET", "/health"): _health_ok,
            ("POST", "/v1/search"): lambda body, headers: (200, _answer_dict()),
        }
    )
    try:
        config = {"daemon": {"url": stub.url, "token": "t-1"}}
        client = make_client("/nonexistent-home", config)
        try:
            assert isinstance(client, DaemonMemoryClient)
            assert (client.mode, client.url) == (MODE_DAEMON, stub.url)
            answer = client.search(SearchRequest(query="Relay Port", mode="fts"))
            assert stub.requests[-1]["headers"]["authorization"] == "Bearer t-1"
            assert answer["error"] is None
        finally:
            client.close()
    finally:
        stub.stop()


def test_make_client_degraded_mode_is_honest():
    from memrack_core.client import make_client

    url = _closed_port_url()
    client = make_client("/nonexistent-home", {"daemon": {"url": url}})
    try:
        assert isinstance(client, DegradedMemoryClient)
        assert (client.mode, client.url) == (MODE_DEGRADED, url)
        answer = client.search(SearchRequest(query="Relay Port", mode="fts"))
        assert answer["error_kind"] == "degraded"
        # no local store was opened for a degraded daemon
        assert not Path("/nonexistent-home").exists()
    finally:
        client.close()


# --- LocalMemoryClient: in-process rack (embedded, the only store owner) -----


def test_make_client_embedded_builds_local_client_with_base_db_rack(tmp_path):
    from memrack_core.client import LocalMemoryClient, make_client
    from memrack_core.kernel import paths

    client = make_client(tmp_path, {})
    try:
        assert isinstance(client, LocalMemoryClient)
        assert (client.mode, client.url) == (MODE_EMBEDDED, None)
        names = client.rack.status()["backends"]
        assert names == ["base-db"]
        assert "base-db" in client.rack.cards
        assert client.rack.cards["base-db"].modes == ["fts", "pointers"]
        assert paths.scope_paths(tmp_path).memrack_db.is_file()
    finally:
        client.close()


def test_local_client_write_search_get_status_roundtrip(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        written = client.write("explicit", "the relay listens on port 9000", tags=["relay"])
        assert written["status"] == "stored"
        target = written["target"]
        assert target.startswith("base-db:")

        answer = client.search(SearchRequest(query="relay", mode="fts"))
        got_targets = [hit["target"] for hit in answer["results"]]
        assert target in got_targets
        assert answer["error"] is None
        assert answer["results"][0]["backend"] == "base-db"

        entry = client.get(target)
        assert entry is not None
        assert entry["content"] == "the relay listens on port 9000"
        assert entry["target"] == target
    finally:
        client.close()


def test_local_client_search_accepts_request_mapping(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        client.write("explicit", "the relay listens on port 9000")
        answer = client.search({"query": "relay", "mode": "fts", "limit": 3})
        assert answer["error"] is None
        assert answer["query"] == "relay"
        assert len(answer["results"]) <= 3
    finally:
        client.close()


def test_local_client_write_error_for_unknown_backend(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        result = client.write("explicit", "the relay listens on port 9000", backend="nope")
        assert "error" in result
        assert "registered: base-db" in result["hint"]
    finally:
        client.close()


def test_local_client_get_unknown_target_and_backend(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        assert client.get("base-db:424242") is None
        assert client.get("no-such-target") is None
        with pytest.raises(ValueError):
            client.get("base-db:1", backend="nope")
    finally:
        client.close()


def test_local_client_status_has_rack_telemetry_and_counters(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        client.write("explicit", "the relay listens on port 9000")
        client.search(SearchRequest(query="relay", mode="fts"))
        status = client.status()
        assert set(status) == {
            "mode", "url", "ok", "error", "error_kind", "rack", "telemetry", "load_errors",
        }
        assert status["mode"] == MODE_EMBEDDED
        assert status["url"] is None
        assert status["ok"] is True
        assert status["rack"]["backends"] == ["base-db"]
        assert status["rack"]["counts"]["backends"] == 1
        assert status["telemetry"]["counters"]["ltm.flows.explicit_search.runs"] >= 1
        assert status["load_errors"] == []
    finally:
        client.close()


def test_local_client_initialize_is_single_shot(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        with pytest.raises(ClientError):
            client.initialize(tmp_path, {})
    finally:
        client.close()


def test_local_client_uninitialized_calls_are_honest(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient()
    with pytest.raises(ClientError):
        client.search(SearchRequest(query="relay", mode="fts"))
    with pytest.raises(ClientError):
        client.write("explicit", "the relay listens on port 9000")
    with pytest.raises(ClientError):
        client.get("base-db:1")
    with pytest.raises(ClientError):
        client.status()


def test_local_client_close_shuts_backends_and_blocks_calls(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    backend = client.rack.backends["base-db"]
    client.close()
    client.close()  # idempotent
    # the backend connection is really gone: a direct backend call now fails
    with pytest.raises(RuntimeError):
        backend.write("explicit", "the relay listens on port 9000")
    with pytest.raises(ClientClosedError):
        client.search(SearchRequest(query="relay", mode="fts"))
    with pytest.raises(ClientClosedError):
        client.get("base-db:1")
    with pytest.raises(ClientClosedError):
        client.status()


def test_local_client_wm_ops_one_instance_per_session(tmp_path):
    from memrack_core.client import LocalMemoryClient
    from memrack_core.wm.ops import WmOps

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        first = client.wm("s-1")
        assert isinstance(first, WmOps)
        assert client.wm("s-1") is first
        assert client.wm("s-2") is not first
        assert first.pinboard.scope.session == "s-1"
    finally:
        client.close()


def test_local_client_recall_select_and_maintenance_through_flows(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        client.write("explicit", "the relay listens on port 9000", tags=["relay"])
        recalled = client.recall("relay", session_id="s-1", limit=5)
        assert recalled["stale"] is False
        assert recalled["hits"], "automatic recall found the written fact"
        assert recalled["pins"], "recall published a pin"
        assert "hits" in recalled and "section" in recalled

        selected = client.select_context(session_id="s-1")
        assert set(selected) >= {"tail_block", "selected", "dropped", "tokens"}
        assert selected["tail_block"] == recalled["section"]

        maintained = client.maintenance(session_id="s-1")
        assert maintained["turn"] >= 1
        assert maintained["ingest"]["ran"] is False
    finally:
        client.close()


def test_local_client_decay_tick_through_maintenance(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        client.write("explicit", "the relay listens on port 9000")
        client.recall("relay", session_id="s-1", limit=5)
        size_before = client.wm("s-1").pinboard.size
        assert size_before >= 1
        for _ in range(12):
            report = client.maintenance(session_id="s-1")
        assert report["pins"] < size_before or report["decay"]["evicted"] >= 0
        assert report["turn"] == 12
    finally:
        client.close()


def test_make_client_daemon_mode_never_opens_the_local_store(tmp_path):
    from memrack_core.client import make_client

    stub = _daemon_stub()
    stub.routes[("GET", "/health")] = _health_ok
    try:
        client = make_client(tmp_path, {"daemon": {"url": stub.url}})
        try:
            client.search(SearchRequest(query="Relay Port", mode="fts"))
        finally:
            client.close()
        assert not (tmp_path / "plugin-data").exists()
    finally:
        stub.stop()


# --- one answer shape across both clients + the MemoryClient contract --------


def test_both_clients_deliver_the_same_answer_shape(tmp_path):
    from memrack_core.client import LocalMemoryClient

    local = LocalMemoryClient().initialize(tmp_path, {})
    stub = _daemon_stub()
    try:
        local.write("explicit", "the relay listens on port 9000")
        local_answer = local.search(SearchRequest(query="Relay Port", mode="fts"))
        daemon_answer = DaemonMemoryClient(stub.url).search(
            SearchRequest(query="Relay Port", mode="fts")
        )
        degraded_answer = DegradedMemoryClient(stub.url).search(
            SearchRequest(query="Relay Port", mode="fts")
        )
        assert set(local_answer) == set(ANSWER_FIELDS)
        assert set(daemon_answer) == set(ANSWER_FIELDS)
        assert set(degraded_answer) == set(ANSWER_FIELDS)
        assert set(local_answer) == set(daemon_answer) == set(degraded_answer)
    finally:
        local.close()
        stub.stop()


def test_memory_client_contract_is_abstract_and_implemented():
    import inspect

    from memrack_core.client import LocalMemoryClient, MemoryClient

    assert inspect.isabstract(MemoryClient)
    assert set(MemoryClient.__abstractmethods__) == {
        "mode", "url", "search", "write", "ingest", "get", "status", "close",
    }
    with pytest.raises(TypeError):
        MemoryClient()
    for impl in (LocalMemoryClient, DaemonMemoryClient, DegradedMemoryClient):
        assert issubclass(impl, MemoryClient)
        assert not inspect.isabstract(impl)


# --- import law: client.py stays Hermes-free and legacy-free -----------------


def test_client_module_imports_only_core_and_stdlib():
    import ast
    import sys

    import memrack_core

    path = Path(memrack_core.__file__).resolve().parent / "client.py"
    tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    allowed = set(sys.stdlib_module_names) | {"memrack_core"}
    forbidden_tops = {
        "memrack", "backends", "buffer", "config_schema", "cli", "hermes_sdk",
        "agent", "plugins", "memrack_hermes", "daemon",
    }
    allowed_core = ("memrack_core.kernel", "memrack_core.ltm", "memrack_core.wm",
                    "memrack_core.flows", "memrack_core.client")

    def check(module, level):
        if level:
            assert level == 1, f"relative escape level={level}"
            return
        top = module.split(".")[0]
        assert top not in forbidden_tops, f"forbidden import {module}"
        assert not top.startswith("hermes"), f"hermes import {module}"
        assert top in allowed, f"non-stdlib import {module}"
        if top == "memrack_core":
            assert module.startswith(allowed_core), f"unexpected core import {module}"

    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                check(alias.name, 0)
        elif isinstance(node, ast.ImportFrom):
            if node.module:
                check(node.module, node.level)
            elif node.level:
                check("", node.level)
        elif isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
            assert node.func.id not in {"print", "__import__"}, f"{node.func.id}() call"


# --- embedded discovery honesty ----------------------------------------------


_DOCKED_BROKEN = """
from memrack_core.ltm.sdk import MemrackBackend


class Broken(MemrackBackend):
    name = "broken-dock"
    built_in = False

    def initialize(self, session_id="", hermes_home=None, provider_config=None, **kwargs):
        raise RuntimeError("broken dock setup")

    def search(self, query, mode, k, session_id=""):
        return []


def export_backend():
    return Broken()
"""


def test_local_client_reports_backend_initialize_failure_honestly(tmp_path):
    from memrack_core.client import LocalMemoryClient

    dock = tmp_path / "plugins" / "memrack" / "backends.d"
    dock.mkdir(parents=True)
    (dock / "broken.py").write_text(_DOCKED_BROKEN, encoding="utf-8")

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        status = client.status()
        assert status["rack"]["backends"] == ["base-db"]
        assert any(
            entry["file"] == "broken-dock" and "initialize failed" in entry["error"]
            for entry in status["load_errors"]
        )
        assert client.load_errors == status["load_errors"]
    finally:
        client.close()


def test_local_client_honours_configured_enabled_backends(tmp_path):
    from memrack_core.client import LocalMemoryClient

    config = {"ltm": {"enabled_backends": ["state-episodic"]}}
    client = LocalMemoryClient().initialize(tmp_path, config)
    try:
        names = client.status()["rack"]["backends"]
        assert names == ["state-episodic"]
        assert "base-db" not in names
    finally:
        client.close()


def test_resolve_invalid_daemon_port_is_degraded_without_url(tmp_path):
    # contract-lock: a configured daemon with an unusable port is honest degraded,
    # never a quiet fallback to embedded
    config = {"daemon": {"enabled": True, "port": "not-a-port"}}
    assert resolve(tmp_path, config) == ("degraded", None)


def test_local_client_wm_requires_an_explicit_session(tmp_path):
    from memrack_core.client import ClientError, LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        with pytest.raises(ClientError) as excinfo:
            client.wm("")
        assert getattr(excinfo.value, "kind", None) == "session_required"
        with pytest.raises(ClientError):
            client.wm("   ")
        # the session-bound flows fail the same way instead of sharing a bucket
        with pytest.raises(ClientError):
            client.select_context(session_id="")
    finally:
        client.close()


def test_local_client_session_pinboards_are_isolated(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        first = client.wm("s-1")
        second = client.wm("s-2")
        assert first is not second
        assert first.pinboard.scope.session == "s-1"
        assert second.pinboard.scope.session == "s-2"
        assert first.pinboard.size == 0 and second.pinboard.size == 0
    finally:
        client.close()


# --- ingest: the one store-owner operation for vec corpus writes -------------


class _Embed:
    """Fake embedder for a real VecBackend (probe + deterministic dim-4 vectors)."""

    def __call__(self, texts, timeout=300):
        texts = list(texts)
        if texts == ["memrack dimension probe"]:
            return [[0.1, 0.2, 0.3, 0.4]]
        return [[float(len(t)) % 7 / 7, 0.5, 0.25, 0.0] for t in texts]


def _embedded_vec_client(monkeypatch, tmp_path, *, vec_async=False, embed=None, batch=32):
    """A LocalMemoryClient whose discovered rack carries a real VecBackend.

    Discovery is the seam: the patched `discover_backends` hands the client a
    real `VecBackend` with an injected embedder, so initialize()/rack/ingest run
    the production path without a network embedder.
    """
    from memrack_core import client as client_module
    from memrack_core.client import LocalMemoryClient
    from memrack_core.ltm.backends.vec import VecBackend

    home = tmp_path / "hermes-home"
    docs = tmp_path / "docs"
    docs.mkdir(parents=True, exist_ok=True)
    vec = VecBackend(embedder=embed or _Embed())
    monkeypatch.setattr(
        client_module, "discover_backends", lambda **kw: ({"vec": vec}, [])
    )
    config = {
        "ltm": {
            "enabled_backends": ["vec"],
            "vec_backfill_batch": batch,
            "vec_ingest_async": bool(vec_async),
            "vec_ingest_roots": str(docs),
        }
    }
    client = LocalMemoryClient().initialize(home, config)
    return client, vec, docs


def _chunked_text(chunks, word="SATZ"):
    return " ".join(f"{word} {i:04d}: " + ("x" * 690) + "." for i in range(chunks))


def test_local_client_ingest_without_a_vec_backend_is_the_existing_honest_error(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        out = client.ingest("wiki:relay.md", text="relay port 443")
        assert out["error"] == (
            "the vec backend is not in the rack (toggle 'vec_in_rack' on in the "
            "memrack config)"
        )
        assert "hint" in out and "memrack_status" in out["hint"]
    finally:
        client.close()


def test_local_client_ingest_refuses_missing_source_ref_and_dual_payload(tmp_path):
    from memrack_core.client import LocalMemoryClient

    client = LocalMemoryClient().initialize(tmp_path, {})
    try:
        missing = client.ingest("", text="body")
        assert "source_ref required" in missing["error"]
        assert "hint" in missing
        both = client.ingest("r", text="t", path="/x")
        assert "exactly ONE of text/path is required" in both["error"]
        assert "hint" in both
        neither = client.ingest("r")
        assert "exactly ONE of text/path is required" in neither["error"]
    finally:
        client.close()


# --- DaemonMemoryClient.ingest: POST /v1/ingest against a loopback stub -----


def _ingest_stub(status=202, payload=None):
    queued = payload if payload is not None else {
        "status": "queued",
        "source_ref": "notes.md",
        "job_id": 4,
        "chunks_est": 2,
        "chunks_total": 2,
        "chunks_done": 0,
        "queue_len": 1,
    }
    return _Stub({("POST", "/v1/ingest"): lambda body, headers: (status, dict(queued))})


def test_daemon_client_ingest_queues_a_job_over_post_v1_ingest():
    stub = _ingest_stub()
    try:
        client = DaemonMemoryClient(stub.url, token="s3cret-token")
        out = client.ingest(
            "notes.md", text="alpha\nbeta", chunk_chars=900, chunk_overlap=50
        )
        assert out == {
            "status": "queued",
            "source_ref": "notes.md",
            "job_id": 4,
            "chunks_est": 2,
            "chunks_total": 2,
            "chunks_done": 0,
            "queue_len": 1,
        }
        sent = stub.requests[-1]
        assert (sent["method"], sent["path"]) == ("POST", "/v1/ingest")
        assert sent["body"] == {
            "source_ref": "notes.md",
            "text": "alpha\nbeta",
            "chunk_chars": 900,
            "chunk_overlap": 50,
        }
        assert sent["headers"]["authorization"] == "Bearer s3cret-token"
    finally:
        stub.stop()


def test_daemon_client_ingest_sends_path_unchanged_and_never_opens_it(tmp_path):
    stub = _ingest_stub(
        payload={
            "status": "queued",
            "source_ref": "wiki:remote.md",
            "job_id": 9,
            "chunks_est": 1,
            "chunks_total": 1,
            "chunks_done": 0,
            "queue_len": 1,
        }
    )
    try:
        client = DaemonMemoryClient(stub.url)
        remote_only = str(tmp_path / "only-on-the-daemon-host.md")
        assert not Path(remote_only).exists()
        out = client.ingest("wiki:remote.md", path=remote_only)
        assert out["status"] == "queued" and out["job_id"] == 9
        sent = stub.requests[-1]
        assert sent["body"] == {"source_ref": "wiki:remote.md", "path": remote_only}
        assert "text" not in sent["body"]
        assert "chunk_chars" not in sent["body"]
    finally:
        stub.stop()


def test_daemon_client_ingest_refuses_pages_honestly_without_a_request():
    stub = _ingest_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        out = client.ingest("notes.md", text="body", pages=3)
        assert out["error"] == "pages is only supported in embedded mode"
        assert "hint" in out
        assert stub.requests == []
    finally:
        stub.stop()


def test_daemon_client_ingest_refuses_missing_source_ref_and_dual_payload():
    stub = _ingest_stub()
    try:
        client = DaemonMemoryClient(stub.url)
        missing = client.ingest("   ", text="body")
        assert "source_ref required" in missing["error"] and "hint" in missing
        both = client.ingest("r", text="t", path="/x")
        assert "exactly ONE of text/path is required" in both["error"]
        assert "hint" in both
        neither = client.ingest("r")
        assert "exactly ONE of text/path is required" in neither["error"]
        assert stub.requests == []
    finally:
        stub.stop()


def test_daemon_client_ingest_http_errors_are_honest_error_dicts():
    for status in (503, 400):
        stub = _Stub(
            {
                ("POST", "/v1/ingest"): lambda body, headers, s=status: (
                    s,
                    {"error": "daemon said no", "error_kind": "ingest_unavailable"},
                )
            }
        )
        try:
            out = DaemonMemoryClient(stub.url).ingest("notes.md", text="body")
            assert f"HTTP {status}" in out["error"]
            assert out["error_kind"] == "daemon_http_error"
            assert "hint" in out
        finally:
            stub.stop()


def test_daemon_client_ingest_unreachable_is_an_honest_error_dict():
    client = DaemonMemoryClient(_closed_port_url(), timeout=0.2)
    out = client.ingest("notes.md", text="body")
    assert "unreachable" in out["error"]
    assert out["error_kind"] == "daemon_unavailable"
    assert "hint" in out


# --- DegradedMemoryClient.ingest: honest error, never a local write ----------


def test_degraded_client_ingest_is_an_honest_error_without_local_fallback():
    client = DegradedMemoryClient("http://127.0.0.1:8765")
    out = client.ingest("notes.md", text="body")
    assert "not reachable" in out["error"] or "not healthy" in out["hint"]
    assert out["error_kind"] == "degraded"
    assert "one store owner" in out["hint"]
    assert "status" not in out and "job_id" not in out


# --- LocalMemoryClient.ingest with a real vec backend (embedded owner) -------
# contract-lock: the embedder is real code (VecBackend) with an injected fake
# embedder; these tests pin the verbatim answer shapes and the store-owner
# path resolution of the embedded client.


def test_local_client_ingest_embedded_vec_ingests_synchronously(monkeypatch, tmp_path):
    from memrack_core.kernel.contracts import SearchRequest

    client, _vec, _docs = _embedded_vec_client(monkeypatch, tmp_path)
    try:
        out = client.ingest(
            "wiki:relay.md", text="relay port 443 " * 20, chunk_chars=900
        )
        assert out["status"] == "ingested"
        assert out["source_ref"] == "wiki:relay.md"
        assert out["chunks_total"] == out["chunks_done"] >= 1
        assert "job_id" not in out  # synchronous import finished, no job taken
        answer = client.search(SearchRequest(query="relay port 443", mode="vec"))
        assert answer["error"] is None
        assert any(hit["backend"] == "vec" for hit in answer["results"])
    finally:
        client.close()


def test_local_client_ingest_embedded_vec_queues_when_async_threshold_exceeded(
    monkeypatch, tmp_path
):
    import time

    client, vec, _docs = _embedded_vec_client(monkeypatch, tmp_path, vec_async=True)
    try:
        out = client.ingest("wiki:big.md", text=_chunked_text(65))
        assert out["status"] == "queued"
        assert isinstance(out["job_id"], int) and out["job_id"] > 0
        assert out["chunks_est"] == 65 and out["chunks_total"] == 65
        assert out["chunks_done"] == 0
        assert out["source_ref"] == "wiki:big.md"
        deadline = time.time() + 15.0
        row = None
        while time.time() < deadline:
            row = vec._store.execute(
                "SELECT state, chunks_done, chunks_total FROM ingest_jobs WHERE id = ?",
                (out["job_id"],),
            ).fetchone()
            if row and row[0] == "done":
                break
            time.sleep(0.01)
        assert row == ("done", 65, 65)
        written = vec._store.execute(
            "SELECT COUNT(*) FROM vecchunks WHERE source_ref = ?", ("wiki:big.md",)
        ).fetchone()[0]
        assert written == 65
    finally:
        client.close()


def test_local_client_ingest_resolves_the_path_on_the_embedded_host(
    monkeypatch, tmp_path
):
    client, _vec, docs = _embedded_vec_client(monkeypatch, tmp_path)
    try:
        doc = docs / "quelle.md"
        doc.write_text("quelle text " * 40, encoding="utf-8")
        out = client.ingest("wiki:quelle.md", path=str(doc), pages=2)
        assert out["status"] == "ingested"
        assert out["chunks_total"] == out["chunks_done"] >= 1
    finally:
        client.close()


def test_local_client_ingest_engine_failure_is_an_honest_error(monkeypatch, tmp_path):
    client, _vec, _docs = _embedded_vec_client(monkeypatch, tmp_path)
    try:
        out = client.ingest("wiki:empty.md", text="   ")
        assert out["error"].startswith("vec ingest failed: ValueError: ")
        assert out["source_ref"] == "wiki:empty.md"
    finally:
        client.close()


class _RecordingVec:
    name = "vec"
    best_for = ""
    limits = ""
    built_in = True
    search_modes = ("vec",)

    def __init__(self):
        self.calls = []

    def add_source(self, **payload):
        self.calls.append(payload)
        return {"status": "ingested", "source_ref": payload["source_ref"]}


def test_local_client_ingest_omits_none_kwargs_and_passes_pages_through(
    monkeypatch, tmp_path
):
    from memrack_core import client as client_module
    from memrack_core.client import LocalMemoryClient

    vec = _RecordingVec()
    monkeypatch.setattr(
        client_module, "discover_backends", lambda **kw: ({"vec": vec}, [])
    )
    client = LocalMemoryClient().initialize(
        tmp_path, {"ltm": {"enabled_backends": ["vec"]}}
    )
    try:
        out = client.ingest("wiki:doc.pdf", path="/tmp/doc.pdf", pages=2)
        assert out["status"] == "ingested"
        assert vec.calls == [
            {"source_ref": "wiki:doc.pdf", "path": "/tmp/doc.pdf", "pages": 2}
        ]
    finally:
        client.close()
