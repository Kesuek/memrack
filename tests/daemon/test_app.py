"""tests/daemon/test_app.py — the daemon REST app against a real loopback server.

Every test drives a real `ThreadingHTTPServer` on 127.0.0.1 (ephemeral port) in
a thread, except the pure dispatch tests (413 payload limit and the foreign
peer guard) which hand a `Request` straight to `app.dispatch`.
"""

import contextlib
import json
import logging
import stat
import time
import urllib.error
import urllib.request
from pathlib import Path

import pytest

import memrack_core
from daemon import auth, store_migrate
from daemon.app import (
    MAX_BODY_BYTES,
    ROUTES,
    DaemonApp,
    Request,
    create_app,
    openapi_spec,
)
from daemon.jobs import JobService
from memrack_core.client import (
    ClientClosedError,
    ClientHTTPError,
    DaemonMemoryClient,
    LocalMemoryClient,
    make_client,
    resolve,
)
from memrack_core.kernel.contracts import ANSWER_FIELDS, SearchAnswer

from ._fakes import FakeIngestBackend

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


def _http(url, *, method="GET", body=None, token=None, headers=None, raw_body=None):
    hdrs = {"Accept": "application/json"}
    data = None
    if raw_body is not None:
        data = raw_body if isinstance(raw_body, bytes) else raw_body.encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    elif body is not None:
        data = json.dumps(body).encode("utf-8")
        hdrs["Content-Type"] = "application/json"
    if token is not None:
        hdrs["Authorization"] = f"Bearer {token}"
    if headers:
        hdrs.update(headers)
    request = urllib.request.Request(url, data=data, headers=hdrs, method=method)
    try:
        with _OPENER.open(request, timeout=5) as response:
            status = response.status
            payload = response.read()
            resp_headers = {k.lower(): v for k, v in response.headers.items()}
    except urllib.error.HTTPError as exc:
        status = exc.code
        payload = exc.read()
        resp_headers = {k.lower(): v for k, v in exc.headers.items()}
    text = payload.decode("utf-8", "replace").strip()
    parsed = json.loads(text) if text else None
    return status, parsed, resp_headers


@contextlib.contextmanager
def _daemon(tmp_path, **kwargs):
    options = {"port": 0, "retry_delay": 0.0, "idle_poll_s": 0.005}
    options.update(kwargs)
    app = create_app(tmp_path, **options)
    try:
        yield app
    finally:
        app.stop()


def _wait_for(predicate, timeout=5.0, interval=0.01):
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        value = predicate()
        if value:
            return value
        time.sleep(interval)
    raise AssertionError("condition not reached before timeout")


class _BoomClient:
    """Client whose ops blow up: the honest 500 path."""

    mode = "embedded"
    url = None

    def __init__(self):
        self.closed = False

    def search(self, req, **kw):
        raise RuntimeError("boom in search")

    def write(self, kind, content, **kw):
        raise RuntimeError("boom in write")

    def get(self, target, **kw):
        raise RuntimeError("boom in get")

    def status(self):
        raise RuntimeError("boom in status")

    def close(self):
        self.closed = True


class _CaptureClient:
    """Client recording the decoded calls (scope forwarding assertions)."""

    mode = "embedded"
    url = None

    def __init__(self):
        self.calls = []
        self.closed = False

    def search(self, req, **kw):
        self.calls.append(("search", req, kw))
        return SearchAnswer(
            query=req.query, mode=req.mode, backend=req.backend
        ).as_dict()

    def write(self, kind, content, **kw):
        self.calls.append(("write", kind, content, kw))
        return {"status": "stored", "target": "fake:1"}

    def get(self, target, **kw):
        self.calls.append(("get", target, kw))
        return {"target": target, "kind": "explicit", "content": "x", "rev": None}

    def status(self):
        return {
            "mode": "embedded",
            "url": None,
            "ok": True,
            "error": None,
            "error_kind": None,
            "rack": {"backends": ["fake"]},
            "telemetry": {"schema": 1, "counters": {}, "gauges": {}, "timers": {}},
            "load_errors": [],
        }

    def close(self):
        self.closed = True


# --- health probe -----------------------------------------------------------


def test_health_without_token_answers_ok_mode_and_version(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, headers = _http(f"{app.url}/health")
        assert status == 200
        assert payload == {"ok": True, "mode": "daemon", "version": memrack_core.__version__}
        assert headers.get("content-type", "").startswith("application/json")
        # the health probe is auth-free even with a wrong bearer header
        status, payload, _ = _http(
            f"{app.url}/health", headers={"Authorization": "Bearer wrong"}
        )
        assert (status, payload["ok"]) == (200, True)


def test_daemon_binds_loopback_by_default(tmp_path):
    with _daemon(tmp_path) as app:
        assert app.host == "127.0.0.1"
        assert app.url.startswith(f"http://127.0.0.1:{app.port}")
        assert app.port > 0
        assert isinstance(app, DaemonApp)


def test_non_loopback_bind_host_is_refused(tmp_path):
    with pytest.raises(ValueError):
        create_app(tmp_path, host="0.0.0.0", start=False)
    with pytest.raises(ValueError):
        create_app(tmp_path, host="192.168.2.60", start=False)


# --- auth -------------------------------------------------------------------


@pytest.mark.parametrize(
    "method,path,body",
    [
        ("POST", "/v1/search", {"query": "x"}),
        ("POST", "/v1/write", {"kind": "explicit", "content": "x"}),
        ("POST", "/v1/get", {"target": "base-db:1"}),
        ("GET", "/v1/status", None),
        ("POST", "/v1/ingest", {"source_ref": "s", "text": "t"}),
        ("GET", "/v1/jobs/1", None),
    ],
)
def test_v1_endpoints_require_a_bearer_token(tmp_path, method, path, body):
    with _daemon(tmp_path) as app:
        status, payload, headers = _http(f"{app.url}{path}", method=method, body=body)
        assert status == 401
        assert payload["error_kind"] == "unauthorized"
        assert payload["error"]
        assert headers.get("www-authenticate") == "Bearer"
        assert app.token not in json.dumps(payload)


def test_wrong_token_is_401_and_never_leaks_the_real_token(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/status", token="definitely-not-the-token"
        )
        assert status == 401
        assert payload["error_kind"] == "unauthorized"
        assert app.token not in json.dumps(payload)


@pytest.mark.parametrize("header", ["Basic abc", "Bearer", "token-only", "Bearer a b"])
def test_malformed_auth_headers_are_401(tmp_path, header):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/status", headers={"Authorization": header}
        )
        assert status == 401
        assert payload["error_kind"] == "unauthorized"


def test_openapi_and_health_need_no_token(tmp_path):
    with _daemon(tmp_path) as app:
        assert _http(f"{app.url}/health")[0] == 200
        status, payload, _ = _http(f"{app.url}/openapi.json")
        assert status == 200
        assert payload["openapi"].startswith("3.")


# --- roundtrip: write / search / get / status -------------------------------


def test_write_returns_a_stored_fact_with_a_target(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        assert status == 200
        assert payload["status"] == "stored"
        assert payload["target"].startswith("base-db:")


def test_search_finds_the_written_fact(tmp_path):
    with _daemon(tmp_path) as app:
        _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "mode": "fts"},
        )
        assert status == 200
        assert set(payload) == set(ANSWER_FIELDS)
        assert payload["error"] is None
        assert payload["query"] == "relay"
        assert [hit["content"] for hit in payload["results"]] == [
            "the relay listens on port 9000"
        ]


def test_search_accepts_a_body_scope_and_touch_false(tmp_path):
    with _daemon(tmp_path) as app:
        _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={
                "query": "relay",
                "mode": "fts",
                "touch": False,
                "scope": {"profile": "default", "client": "daemon", "session": "s1"},
            },
        )
        assert status == 200
        assert payload["error"] is None
        assert payload["results"]


def test_get_returns_the_entry_and_null_for_unknown_targets(tmp_path):
    with _daemon(tmp_path) as app:
        _status, written, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        target = written["target"]
        status, payload, _ = _http(
            f"{app.url}/v1/get", method="POST", token=app.token, body={"target": target}
        )
        assert status == 200
        assert payload["target"] == target
        assert payload["content"] == "the relay listens on port 9000"
        status, payload, _ = _http(
            f"{app.url}/v1/get",
            method="POST",
            token=app.token,
            body={"target": "base-db:424242"},
        )
        assert status == 200
        assert payload is None


def test_status_reports_rack_telemetry_and_jobs(tmp_path):
    with _daemon(tmp_path) as app:
        _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        status, payload, _ = _http(f"{app.url}/v1/status", token=app.token)
        assert status == 200
        assert payload["mode"] == "daemon"
        assert payload["ok"] is True
        assert payload["rack"]["backends"] == ["base-db"]
        assert payload["rack"]["counts"]["backends"] == 1
        assert payload["telemetry"]["schema"] == 1
        assert "ltm.flows.explicit_search.runs" in payload["telemetry"]["counters"]
        assert payload["load_errors"] == []
        assert payload["jobs"] == {
            "available": False,
            "running": False,
            "backend": None,
            "counts": {},
        }


# --- scope key handling -----------------------------------------------------


def test_scope_headers_are_validated_and_accepted(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/status",
            token=app.token,
            headers={
                "X-Memrack-Profile": "default",
                "X-Memrack-Client": "daemon",
                "X-Memrack-Agent": "bot-1",
            },
        )
        assert status == 200
        status, payload, _ = _http(
            f"{app.url}/v1/status",
            token=app.token,
            headers={"X-Memrack-Profile": "Bad Profile"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_scope"


def test_scope_body_field_overrides_headers(tmp_path):
    capture = _CaptureClient()
    app = create_app(tmp_path, port=0, client=capture)
    try:
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            headers={"X-Memrack-Session": "header-session"},
            body={
                "query": "relay",
                "mode": "fts",
                "scope": {"profile": "work", "session": "body-session"},
            },
        )
        assert status == 200
        assert payload["error"] is None
        _kind, req, _kw = capture.calls[-1]
        assert req.scope.profile == "work"
        assert req.scope.session == "body-session"
        assert req.scope.client == "daemon"
    finally:
        app.stop()


def test_scope_session_header_is_forwarded_to_write(tmp_path):
    capture = _CaptureClient()
    app = create_app(tmp_path, port=0, client=capture)
    try:
        status, _payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            headers={"X-Memrack-Session": "sess-9"},
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        assert status == 200
        _op, _kind, _content, kwargs = capture.calls[-1]
        assert kwargs["session_id"] == "sess-9"
        # an explicit body session_id wins over the scope session
        status, _payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            headers={"X-Memrack-Session": "sess-9"},
            body={
                "kind": "explicit",
                "content": "another fact",
                "session_id": "body-sess",
            },
        )
        assert status == 200
        _op, _kind, _content, kwargs = capture.calls[-1]
        assert kwargs["session_id"] == "body-sess"
    finally:
        app.stop()


def test_hermes_home_must_match_the_daemon_home(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "hermes_home": str(tmp_path / "other-home")},
        )
        assert status == 400
        assert payload["error_kind"] == "scope_mismatch"
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "hermes_home": str(tmp_path)},
        )
        assert status == 200
        assert payload["error"] is None
        # header form is checked the same way
        status, payload, _ = _http(
            f"{app.url}/v1/status",
            token=app.token,
            headers={"X-Memrack-Home": str(tmp_path / "other-home")},
        )
        assert status == 400
        assert payload["error_kind"] == "scope_mismatch"


def test_unknown_scope_fields_are_rejected(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "scope": {"bogus": 1}},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_scope"
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "scope": "not-an-object"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_scope"


# --- honest errors: 400 / 404 / 405 / 413 / 500 -----------------------------


def test_invalid_json_body_is_400_invalid_json(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            raw_body="{not json",
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_json"
        assert payload["error"]


def test_non_object_json_body_is_400_invalid_request(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/search", method="POST", token=app.token, raw_body="[1, 2]"
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"


def test_empty_post_body_is_400_invalid_request(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/search", method="POST", token=app.token, raw_body=b""
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"


def test_search_rejects_invalid_contract_values_and_unknown_fields(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "mode": "BAD MODE!"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "bogus": 1},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"
        assert "bogus" in payload["error"]
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "touch": "yes"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"


def test_write_input_validation_and_flow_errors_are_honest(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "x", "tags": "not-a-list"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "semantic", "content": "the relay listens on port 9000"},
        )
        assert status == 400
        assert payload["error_kind"] == "write_failed"
        assert "write kind" in payload["error"]
        assert payload["hint"]
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={
                "kind": "explicit",
                "content": "the relay listens on port 9000",
                "backend": "nope",
            },
        )
        assert status == 400
        assert payload["error_kind"] == "write_failed"
        assert "registered: base-db" in payload["hint"]
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "   "},
        )
        assert status == 400
        assert payload["error_kind"] == "write_failed"


def test_get_input_errors_are_400(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/get", method="POST", token=app.token, body={}
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"
        status, payload, _ = _http(
            f"{app.url}/v1/get",
            method="POST",
            token=app.token,
            body={"target": "base-db:1", "backend": "nope"},
        )
        assert status == 400
        assert payload["error_kind"] == "invalid_request"


def test_unknown_route_is_404_not_found(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(f"{app.url}/nope")
        assert status == 404
        assert payload["error_kind"] == "not_found"
        status, payload, _ = _http(f"{app.url}/v1/unknown", token=app.token)
        assert status == 404
        assert payload["error_kind"] == "not_found"


def test_wrong_method_is_405_with_allow_header(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, headers = _http(
            f"{app.url}/v1/search", method="GET", token=app.token
        )
        assert status == 405
        assert payload["error_kind"] == "method_not_allowed"
        assert headers.get("allow") == "POST"
        status, payload, headers = _http(f"{app.url}/health", method="POST")
        assert status == 405
        assert payload["error_kind"] == "method_not_allowed"
        assert headers.get("allow") == "GET"


def test_handler_exception_is_500_internal_error(tmp_path):
    boom = _BoomClient()
    app = create_app(tmp_path, port=0, client=boom)
    try:
        status, payload, _ = _http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay"},
        )
        assert status == 500
        assert payload["error_kind"] == "internal_error"
        assert "boom in search" in payload["error"]
        status, payload, _ = _http(f"{app.url}/v1/status", token=app.token)
        assert status == 500
        assert payload["error_kind"] == "internal_error"
        assert "boom in status" in payload["error"]
    finally:
        app.stop()
    assert boom.closed is True


def test_payload_too_large_is_413(tmp_path):
    app = create_app(tmp_path, start=False)
    try:
        request = Request(
            method="POST",
            path="/v1/search",
            query={},
            headers={"authorization": f"Bearer {app.token}"},
            body=b'{"query":"' + b"a" * (MAX_BODY_BYTES + 10) + b'"}',
            peer=None,
        )
        response = app.dispatch(request)
        assert response.status == 413
        assert response.body["error_kind"] == "payload_too_large"
    finally:
        app.stop()


def test_non_loopback_peer_is_refused_with_403(tmp_path):
    app = create_app(tmp_path, start=False)
    try:
        foreign = ("10.1.2.3", 5000)
        health = app.dispatch(
            Request(
                method="GET",
                path="/health",
                query={},
                headers={},
                body=b"",
                peer=foreign,
            )
        )
        assert health.status == 403
        assert health.body["error_kind"] == "forbidden"
        status = app.dispatch(
            Request(
                method="GET",
                path="/v1/status",
                query={},
                headers={"authorization": f"Bearer {app.token}"},
                body=b"",
                peer=foreign,
            )
        )
        assert status.status == 403
        assert status.body["error_kind"] == "forbidden"
    finally:
        app.stop()


# --- OpenAPI ----------------------------------------------------------------


_EXPECTED_ROUTES = {
    ("/health", "get"),
    ("/v1/search", "post"),
    ("/v1/write", "post"),
    ("/v1/get", "post"),
    ("/v1/status", "get"),
    ("/v1/ingest", "post"),
    ("/v1/jobs/{id}", "get"),
    ("/v1/tools", "get"),
    ("/mcp", "post"),
    ("/", "get"),
    ("/api/overview", "get"),
    ("/openapi.json", "get"),
}


def test_openapi_lists_every_route():
    spec = openapi_spec()
    actual = {
        (path, method)
        for path, operations in spec["paths"].items()
        for method in operations
    }
    assert actual == _EXPECTED_ROUTES
    operation_ids = {
        operations[method]["operationId"]
        for operations in spec["paths"].values()
        for method in operations
    }
    assert len(operation_ids) == len(_EXPECTED_ROUTES)
    assert spec["openapi"].startswith("3.")
    assert spec["info"]["version"] == memrack_core.__version__


def test_openapi_is_deterministic(tmp_path):
    first = json.dumps(openapi_spec(), sort_keys=True)
    second = json.dumps(openapi_spec(), sort_keys=True)
    assert first == second
    with _daemon(tmp_path) as app:
        status_a, payload_a, _ = _http(f"{app.url}/openapi.json")
        status_b, payload_b, _ = _http(f"{app.url}/openapi.json")
        assert (status_a, status_b) == (200, 200)
        assert payload_a == payload_b == openapi_spec()


def test_openapi_marks_bearer_security_where_auth_is_required():
    spec = openapi_spec()
    free_paths = {"/health", "/openapi.json", "/"}
    for path, operations in spec["paths"].items():
        for method, operation in operations.items():
            if path in free_paths:
                assert "security" not in operation, (path, method)
            else:
                assert operation["security"] == [{"bearerAuth": []}], (path, method)
    scheme = spec["components"]["securitySchemes"]["bearerAuth"]
    assert scheme == {"type": "http", "scheme": "bearer"}


def test_openapi_post_routes_carry_request_schemas():
    spec = openapi_spec()
    for path, operations in spec["paths"].items():
        for method, operation in operations.items():
            if method != "post":
                continue
            schema = operation["requestBody"]["content"]["application/json"]["schema"]
            assert schema["type"] == "object", (path, method)
            assert operation["requestBody"]["required"] is True
    schemas = spec["components"]["schemas"]
    assert "ScopeKey" in schemas and "Error" in schemas
    assert set(schemas["ScopeKey"]["properties"]) >= {
        "profile",
        "client",
        "session",
        "agent",
    }
    assert len(ROUTES) >= 8


# --- jobs over the REST surface ---------------------------------------------


def test_ingest_is_honest_503_without_an_ingest_backend(tmp_path):
    with _daemon(tmp_path) as app:
        status, payload, _ = _http(
            f"{app.url}/v1/ingest",
            method="POST",
            token=app.token,
            body={"source_ref": "notes.md", "text": "alpha"},
        )
        assert status == 503
        assert payload["error_kind"] == "ingest_unavailable"
        assert "ingest" in payload["error"]


def test_ingest_enqueues_and_job_polls_to_done(tmp_path):
    fake = FakeIngestBackend()
    service = JobService(fake, retry_delay=0.0, idle_poll_s=0.005)
    app = create_app(tmp_path, port=0, jobs=service)
    try:
        status, payload, _ = _http(
            f"{app.url}/v1/ingest",
            method="POST",
            token=app.token,
            body={"source_ref": "notes.md", "text": "alpha\nbeta"},
        )
        assert status == 202
        assert payload["status"] == "queued"
        assert payload["source_ref"] == "notes.md"
        job_id = payload["job_id"]

        def finished():
            code, body, _ = _http(f"{app.url}/v1/jobs/{job_id}", token=app.token)
            assert code == 200
            return body if body["state"] == "done" else None

        job = _wait_for(finished)
        assert job["chunks_total"] == 2
        assert job["chunks_done"] == 2
        assert job["progress"] == 1.0
        assert job["error"] is None
        assert fake.finalized == ["notes.md"]

        status, payload, _ = _http(f"{app.url}/v1/jobs/999999", token=app.token)
        assert status == 404
        assert payload["error_kind"] == "job_not_found"
    finally:
        app.stop()
    assert service.running is False


def test_ingest_validation_errors_are_400(tmp_path):
    fake = FakeIngestBackend()
    service = JobService(fake, retry_delay=0.0, idle_poll_s=0.005)
    with _daemon(tmp_path, jobs=service) as app:
        bodies = [
            {"text": "alpha"},
            {"source_ref": "notes.md"},
            {"source_ref": "notes.md", "text": "alpha", "path": "/tmp/x"},
            {"source_ref": "notes.md", "text": 123},
            {"source_ref": "notes.md", "text": "alpha", "chunk_chars": -1},
            {"source_ref": "notes.md", "text": "alpha", "bogus": 1},
        ]
        for body in bodies:
            status, payload, _ = _http(
                f"{app.url}/v1/ingest", method="POST", token=app.token, body=body
            )
            assert status == 400, body
            assert payload["error_kind"] == "invalid_request", body
    assert service.running is False


def test_job_id_must_be_a_positive_integer(tmp_path):
    with _daemon(tmp_path) as app:
        for bad in ("abc", "0", "-1", "1.5"):
            status, payload, _ = _http(
                f"{app.url}/v1/jobs/{bad}", token=app.token
            )
            assert status == 400, bad
            assert payload["error_kind"] == "invalid_request", bad
        status, payload, _ = _http(f"{app.url}/v1/jobs/1", token=app.token)
        assert status == 404
        assert payload["error_kind"] == "job_not_found"


def test_status_includes_the_jobs_summary(tmp_path):
    fake = FakeIngestBackend()
    service = JobService(fake, retry_delay=0.0, idle_poll_s=0.005)
    with _daemon(tmp_path, jobs=service) as app:
        status, payload, _ = _http(f"{app.url}/v1/status", token=app.token)
        assert status == 200
        assert payload["jobs"] == {
            "available": True,
            "running": True,
            "backend": "fake",
            "counts": {},
        }


# --- lifecycle, token file, logging -----------------------------------------


def test_token_file_is_0600_in_the_store_dir(tmp_path):
    with _daemon(tmp_path) as app:
        token_file = auth.token_path(app.store_dir)
        assert token_file == tmp_path / "plugin-data" / "memrack" / "daemon.token"
        assert token_file.is_file()
        assert stat.S_IMODE(token_file.stat().st_mode) == 0o600
        assert token_file.read_text(encoding="utf-8").strip() == app.token
        marker = tmp_path / "plugin-data" / "memrack" / store_migrate.STORE_MARKER_NAME
        assert marker.is_file()
        assert json.loads(marker.read_text(encoding="utf-8")) == {"schema": 1}


def test_token_is_reused_across_restarts_and_never_logged(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    app = create_app(tmp_path, port=0)
    try:
        token = app.token
        _http(f"{app.url}/health")
        _http(f"{app.url}/v1/status", token=token)
        _http(f"{app.url}/v1/status", token="wrong-token")
    finally:
        app.stop()
    restarted = create_app(tmp_path, port=0, start=False)
    try:
        assert restarted.token == token
    finally:
        restarted.stop()
    logged = " ".join(record.getMessage() for record in caplog.records)
    assert token not in logged
    assert "daemon.token" in logged


def test_start_false_defers_the_server_until_start_is_called(tmp_path):
    app = create_app(tmp_path, port=0, start=False)
    try:
        assert app.url is None
        assert app.start() is app
        assert app.url.startswith("http://127.0.0.1:")
        url = app.url
        status, payload, _ = _http(f"{url}/health")
        assert (status, payload["ok"]) == (200, True)
    finally:
        app.stop()
    # after stop the loopback port is closed
    assert app.url is None
    with pytest.raises((urllib.error.URLError, OSError)):
        _http(f"{url}/health")


def test_stop_closes_the_store_and_is_idempotent(tmp_path):
    local = LocalMemoryClient().initialize(tmp_path, {})
    app = create_app(tmp_path, port=0, client=local)
    try:
        status, payload, _ = _http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        assert status == 200
    finally:
        app.stop()
        app.stop()
    with pytest.raises(ClientClosedError):
        local.search({"query": "relay", "mode": "fts"})
    # a fresh daemon on the same store home picks the existing marker + token up
    restarted = create_app(tmp_path, port=0)
    try:
        assert restarted.token == app.token
        assert store_migrate.read_store_version(tmp_path) == 1
        status, payload, _ = _http(f"{restarted.url}/health")
        assert status == 200
    finally:
        restarted.stop()


# --- DaemonMemoryClient <-> real daemon integration -------------------------


def test_daemon_memory_client_roundtrip_against_the_real_daemon(tmp_path):
    with _daemon(tmp_path) as app:
        config = {"daemon": {"url": app.url, "token": app.token}}
        assert resolve(tmp_path, config) == ("daemon", app.url)
        client = make_client(tmp_path, config)
        assert isinstance(client, DaemonMemoryClient)
        try:
            assert client.mode == "daemon"
            assert client.url == app.url

            written = client.write(
                "explicit", "the relay listens on port 9000", tags=["relay"]
            )
            assert written["status"] == "stored"
            target = written["target"]
            assert target.startswith("base-db:")

            answer = client.search({"query": "relay", "mode": "fts"})
            assert set(answer) == set(ANSWER_FIELDS)
            assert answer["error"] is None
            assert target in [hit["target"] for hit in answer["results"]]

            heat_free = client.search({"query": "relay", "mode": "fts"}, touch=False)
            assert heat_free["error"] is None
            assert target in [hit["target"] for hit in heat_free["results"]]

            entry = client.get(target)
            assert entry["target"] == target
            assert entry["content"] == "the relay listens on port 9000"

            status = client.status()
            assert status["mode"] == "daemon"
            assert status["url"] == app.url
            assert status["ok"] is True
            assert status["rack"]["backends"] == ["base-db"]
            assert status["telemetry"]["schema"] == 1
            assert status["load_errors"] == []
            assert status["jobs"]["available"] is False
        finally:
            client.close()


def test_daemon_memory_client_with_a_wrong_token_is_honest(tmp_path):
    with _daemon(tmp_path) as app:
        client = DaemonMemoryClient(app.url, token="wrong-token")
        try:
            answer = client.search({"query": "relay", "mode": "fts"})
            assert set(answer) == set(ANSWER_FIELDS)
            assert answer["error_kind"] == "daemon_http_error"
            assert "401" in answer["error"]
            result = client.write("explicit", "the relay listens on port 9000")
            assert result["error_kind"] == "daemon_http_error"
            with pytest.raises(ClientHTTPError) as excinfo:
                client.get("base-db:1")
            assert excinfo.value.status == 401
            status = client.status()
            assert status["ok"] is False
            assert status["error_kind"] == "daemon_http_error"
        finally:
            client.close()
