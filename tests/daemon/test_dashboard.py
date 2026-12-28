"""tests/daemon/test_dashboard.py — the read-only dashboard: `/` + `/api/overview`.

`GET /` is one self-contained HTML page (no external CDN, no secrets, no write
actions) carrying the four stations status / backends / queue / telemetry. The
numbers come from `GET /api/overview` only: the client status, the kernel
`telemetry.snapshot()` and the job-queue summary. `/api/overview` carries the
same bearer law as `/v1/*`; everything is loopback-only and read-only.
"""

import json

import memrack_core
from daemon import dashboard
from daemon.app import Request, create_app, openapi_spec
from daemon.jobs import JobService
from memrack_core.kernel import telemetry

from ._fakes import FakeIngestBackend, RecordingClient
from ._http import daemon_app, http

_SECRET_PARTS = (
    "token",
    "secret",
    "password",
    "passwd",
    "credential",
    "authorization",
    "cookie",
    "api_key",
    "apikey",
)


def _all_keys(value):
    if isinstance(value, dict):
        for key, item in value.items():
            yield str(key)
            yield from _all_keys(item)
    elif isinstance(value, list):
        for item in value:
            yield from _all_keys(item)


def _secretish_keys(value):
    return [
        key
        for key in _all_keys(value)
        if any(part in key.lower() for part in _SECRET_PARTS)
    ]


# ── the static page ──────────────────────────────────────────────────────────


def test_dashboard_index_is_200_html_with_the_four_stations(tmp_path):
    with daemon_app(tmp_path) as app:
        status, html, headers = http(f"{app.url}/")
        assert status == 200
        assert headers.get("content-type", "").startswith("text/html")
        assert dashboard.STATIONS == ("status", "backends", "queue", "telemetry")
        for station in dashboard.STATIONS:
            assert f'data-station="{station}"' in html
        assert "memrack daemon" in html


def test_dashboard_index_is_self_contained_without_external_assets(tmp_path):
    with daemon_app(tmp_path) as app:
        _status, html, _ = http(f"{app.url}/")
        lowered = html.lower()
        assert "http://" not in lowered and "https://" not in lowered
        assert "cdn" not in lowered
        assert "<script src" not in lowered
        assert "<link" not in lowered
        assert "<img" not in lowered
        assert "@import" not in lowered


def test_dashboard_index_has_no_write_actions(tmp_path):
    with daemon_app(tmp_path) as app:
        _status, html, _ = http(f"{app.url}/")
        for verb in ("POST", "PUT", "PATCH", "DELETE"):
            assert verb not in html
        assert "<form" not in html.lower()


def test_dashboard_index_only_reads_the_overview_endpoint(tmp_path):
    with daemon_app(tmp_path) as app:
        _status, html, _ = http(f"{app.url}/")
        assert 'fetch("/api/overview"' in html
        assert "/v1/" not in html, "the page never touches the REST v1 surface"


def test_dashboard_index_carries_no_client_data_and_no_token(tmp_path):
    marker = "MARKER-ONLY-IN-THE-STATUS-7f3a"
    client = RecordingClient(
        status={
            "mode": "embedded",
            "url": None,
            "ok": False,
            "error": marker,
            "error_kind": "client_error",
            "rack": {"backends": ["x"], "cards": {}, "counts": {}},
            "telemetry": None,
            "load_errors": [],
        }
    )
    with daemon_app(tmp_path, client=client, token="sekret-dashboard-token") as app:
        status, html, _ = http(f"{app.url}/")
        assert status == 200
        assert "sekret-dashboard-token" not in html
        assert marker not in html, "the page is static: no status data embedded"


# ── /api/overview: auth + shape ──────────────────────────────────────────────


def test_api_overview_requires_a_bearer_token(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, headers = http(f"{app.url}/api/overview")
        assert status == 401
        assert payload["error_kind"] == "unauthorized"
        assert headers.get("www-authenticate") == "Bearer"
        assert app.token not in json.dumps(payload)
        status, payload, _ = http(f"{app.url}/api/overview", token="wrong-token")
        assert status == 401
        assert payload["error_kind"] == "unauthorized"


def test_dashboard_routes_in_openapi_auth_law():
    spec = openapi_spec()
    assert "security" not in spec["paths"]["/"]["get"]
    assert spec["paths"]["/api/overview"]["get"]["security"] == [{"bearerAuth": []}]


def test_api_overview_carries_status_telemetry_and_queue_fields(tmp_path):
    with daemon_app(tmp_path) as app:
        status, payload, _ = http(f"{app.url}/api/overview", token=app.token)
        assert status == 200
        assert set(payload) == {"ok", "mode", "version", "status", "telemetry", "queue"}
        assert payload["ok"] is True
        assert payload["mode"] == "daemon"
        assert payload["version"] == memrack_core.__version__
        status_part = payload["status"]
        assert set(status_part) == {
            "mode",
            "url",
            "ok",
            "error",
            "error_kind",
            "load_errors",
            "rack",
        }
        assert status_part["ok"] is True
        assert status_part["load_errors"] == []
        assert status_part["rack"]["backends"] == ["base-db"]
        assert status_part["rack"]["cards"]["base-db"]["best_for"]
        assert payload["queue"] == app.jobs.summary()


def test_api_overview_telemetry_equals_the_kernel_snapshot(tmp_path):
    with daemon_app(tmp_path) as app:
        http(
            f"{app.url}/v1/write",
            method="POST",
            token=app.token,
            body={"kind": "explicit", "content": "the relay listens on port 9000"},
        )
        http(
            f"{app.url}/v1/search",
            method="POST",
            token=app.token,
            body={"query": "relay", "mode": "fts"},
        )
        status, payload, _ = http(f"{app.url}/api/overview", token=app.token)
        assert status == 200
        assert payload["telemetry"] == telemetry.snapshot()
        assert set(payload["telemetry"]) == {"schema", "counters", "gauges", "timers"}
        assert payload["telemetry"]["schema"] == telemetry.SNAPSHOT_SCHEMA
        counters = payload["telemetry"]["counters"]
        assert counters["ltm.flows.explicit_search.runs"] >= 1
        assert "ltm.flows.explicit_search.runs" in counters


def test_api_overview_queue_summary_reflects_the_ingest_service(tmp_path):
    fake = FakeIngestBackend()
    service = JobService(fake, retry_delay=0.0, idle_poll_s=0.005)
    with daemon_app(tmp_path, jobs=service) as app:
        status, payload, _ = http(f"{app.url}/api/overview", token=app.token)
        assert status == 200
        assert payload["queue"] == app.jobs.summary()
        assert payload["queue"]["available"] is True
        assert payload["queue"]["running"] is True
        assert payload["queue"]["backend"] == "fake"
        assert payload["queue"]["counts"] == {}


def test_api_overview_reports_an_error_status_honestly(tmp_path):
    client = RecordingClient(
        status={
            "mode": "embedded",
            "url": None,
            "ok": False,
            "error": "rack unavailable",
            "error_kind": "client_error",
            "rack": None,
            "telemetry": None,
            "load_errors": [{"file": "broken", "error": "initialize failed"}],
        }
    )
    with daemon_app(tmp_path, client=client) as app:
        status, payload, _ = http(f"{app.url}/api/overview", token=app.token)
        assert status == 200
        assert payload["ok"] is False
        assert payload["status"]["ok"] is False
        assert payload["status"]["error"] == "rack unavailable"
        assert payload["status"]["error_kind"] == "client_error"
        assert payload["status"]["rack"] == {}
        assert payload["status"]["load_errors"] == [
            {"file": "broken", "error": "initialize failed"}
        ]


# ── no secrets anywhere ──────────────────────────────────────────────────────


def test_api_overview_scrubs_secret_keys_and_redacts_the_token(tmp_path):
    token = "sekret-overview-token"
    leaky_card = {
        "best_for": "test",
        "limits": "none",
        "token": token,
        "api_key": "sk-live-should-not-leak",
        "password": "hunter2",
        "session_token": "abc",
        "note": f"Authorization: Bearer {token}",
    }
    leaky_status = {
        "mode": "embedded",
        "url": None,
        "ok": True,
        "error": None,
        "error_kind": None,
        "rack": {
            "backends": ["leaky"],
            "cards": {"leaky": leaky_card},
            "counts": {"backends": 1},
        },
        "telemetry": {"schema": 1, "counters": {}, "gauges": {}, "timers": {}},
        "load_errors": [{"file": "leaky", "error": f"auth failed with token {token}"}],
        "authorization": f"Bearer {token}",
    }
    client = RecordingClient(status=leaky_status)
    with daemon_app(tmp_path, client=client, token=token) as app:
        status, payload, _ = http(f"{app.url}/api/overview", token=token)
        assert status == 200
        text = json.dumps(payload)
        assert token not in text
        assert "sk-live-should-not-leak" not in text
        assert "hunter2" not in text
        assert _secretish_keys(payload) == []
        card = payload["status"]["rack"]["cards"]["leaky"]
        assert card["best_for"] == "test"
        assert card["note"] == f"Authorization: Bearer {dashboard.REDACTED}"
        assert payload["status"]["load_errors"] == [
            {"file": "leaky", "error": f"auth failed with token {dashboard.REDACTED}"}
        ]
        assert leaky_card["token"] == token, "scrubbing copies, never mutates the source"


def test_scrub_secrets_handles_nested_structures():
    raw = {
        "ok": 1,
        "nested": {
            "secret": "s",
            "password": "p",
            "items": [{"api_key": "k", "keep": "v"}, "plain", 3],
            "Authorization": "Bearer abc",
        },
        "list": [None, 2.5, {"token": "t"}],
    }
    scrubbed = dashboard.scrub_secrets(raw, token="abc")
    assert scrubbed == {
        "ok": 1,
        "nested": {"items": [{"keep": "v"}, "plain", 3]},
        "list": [None, 2.5, {}],
    }
    assert dashboard.scrub_secrets("token abc here", token="abc") == (
        f"token {dashboard.REDACTED} here"
    )


# ── loopback + read-only law ─────────────────────────────────────────────────


def test_dashboard_endpoints_refuse_non_loopback_peers(tmp_path):
    app = create_app(tmp_path, start=False)
    try:
        foreign = ("10.1.2.3", 5000)
        for path in ("/", "/api/overview"):
            response = app.dispatch(
                Request(
                    method="GET",
                    path=path,
                    query={},
                    headers={"authorization": f"Bearer {app.token}"},
                    body=b"",
                    peer=foreign,
                )
            )
            assert response.status == 403, path
            assert response.body["error_kind"] == "forbidden", path
    finally:
        app.stop()


def test_dashboard_endpoints_are_read_only(tmp_path):
    with daemon_app(tmp_path) as app:
        for path in ("/", "/api/overview"):
            status, payload, headers = http(
                f"{app.url}{path}", method="POST", token=app.token, body={}
            )
            assert status == 405, path
            assert payload["error_kind"] == "method_not_allowed", path
            assert headers.get("allow") == "GET", path


def test_dashboard_module_surface():
    assert dashboard.INDEX_PATH.is_file()
    assert dashboard.INDEX_PATH.name == "index.html"
    assert dashboard.REDACTED
    html = dashboard.index_html()
    assert 'data-station="telemetry"' in html
    assert dashboard.scrub_secrets({"token": "x"}, token="") == {}
