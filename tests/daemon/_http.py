"""tests/daemon/_http.py — shared loopback HTTP helper for the daemon tests.

One opener (proxy-less: 127.0.0.1 must never go through a proxy), one context
manager that builds a real `DaemonApp` on an ephemeral port, and a request
helper that decodes JSON answers and hands non-JSON bodies (the dashboard
HTML) back as text.
"""

import contextlib
import json
import urllib.error
import urllib.request

from daemon.app import create_app

__all__ = ["DaemonHandle", "daemon_app", "http"]

_OPENER = urllib.request.build_opener(urllib.request.ProxyHandler({}))


class DaemonHandle:
    """The started daemon plus the URL captured before `stop()` clears it."""

    def __init__(self, app, url):
        self.app = app
        self.url = url
        self.token = app.token

    def __getattr__(self, name):
        return getattr(self.app, name)


@contextlib.contextmanager
def daemon_app(home, **kwargs):
    """Start a real loopback daemon for one test and stop it afterwards."""
    options = {"port": 0, "retry_delay": 0.0, "idle_poll_s": 0.005}
    options.update(kwargs)
    app = create_app(home, **options)
    handle = DaemonHandle(app, app.url)
    try:
        yield handle
    finally:
        app.stop()


def http(url, *, method="GET", body=None, token=None, headers=None, raw_body=None):
    """One loopback request -> (status, decoded_json_or_text, lowercased headers)."""
    hdrs = {"Accept": "application/json, text/html"}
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
    text = payload.decode("utf-8", "replace")
    content_type = resp_headers.get("content-type", "")
    if content_type.startswith("application/json") and text.strip():
        parsed = json.loads(text)
    else:
        parsed = text
    return status, parsed, resp_headers
