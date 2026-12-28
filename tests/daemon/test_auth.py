"""tests/daemon/test_auth.py — loopback token (0600), bearer check, loopback guards."""

import logging
import stat

import pytest

from daemon import auth


def test_token_path_lives_in_the_store_dir(tmp_path):
    path = auth.token_path(tmp_path)
    assert path == tmp_path / "daemon.token"
    assert auth.TOKEN_FILE_NAME == "daemon.token"


def test_ensure_token_creates_a_0600_token_file(tmp_path):
    store_dir = tmp_path / "plugin-data" / "memrack"
    token = auth.ensure_token(store_dir)
    path = auth.token_path(store_dir)
    assert path.is_file()
    assert stat.S_IMODE(path.stat().st_mode) == 0o600
    assert isinstance(token, str) and len(token) >= 32
    assert path.read_text(encoding="utf-8").strip() == token
    assert auth.read_token(store_dir) == token


def test_ensure_token_reuses_an_existing_token(tmp_path):
    store_dir = tmp_path / "store"
    first = auth.ensure_token(store_dir)
    second = auth.ensure_token(store_dir)
    assert second == first
    assert auth.token_path(store_dir).read_text(encoding="utf-8").strip() == first


def test_ensure_token_repairs_loose_permissions(tmp_path):
    store_dir = tmp_path / "store"
    token = auth.ensure_token(store_dir)
    path = auth.token_path(store_dir)
    path.chmod(0o644)
    assert auth.ensure_token(store_dir) == token
    assert stat.S_IMODE(path.stat().st_mode) == 0o600


def test_ensure_token_replaces_an_empty_token_file(tmp_path):
    store_dir = tmp_path / "store"
    store_dir.mkdir(parents=True)
    path = auth.token_path(store_dir)
    path.write_text("  \n", encoding="utf-8")
    path.chmod(0o600)
    token = auth.ensure_token(store_dir)
    assert token.strip() == token and token
    assert path.read_text(encoding="utf-8").strip() == token


def test_ensure_token_uses_the_injected_generator_only_when_missing(tmp_path):
    calls = []

    def generate():
        calls.append("call")
        return "generated-token-value-1"

    store_dir = tmp_path / "store"
    assert auth.ensure_token(store_dir, generate=generate) == "generated-token-value-1"
    assert auth.ensure_token(store_dir, generate=generate) == "generated-token-value-1"
    assert calls == ["call"]


def test_ensure_token_rejects_an_invalid_generated_token(tmp_path):
    with pytest.raises(ValueError):
        auth.ensure_token(tmp_path / "store", generate=lambda: "  ")
    with pytest.raises(ValueError):
        auth.ensure_token(tmp_path / "store", generate=lambda: "has space")


def test_generate_token_is_random_and_urlsafe():
    first = auth.generate_token()
    second = auth.generate_token()
    assert first != second
    assert first.isascii() and " " not in first
    assert len(first) >= 32


def test_read_token_without_a_file_returns_none(tmp_path):
    assert auth.read_token(tmp_path / "missing") is None


def test_extract_bearer_accepts_wellformed_headers():
    assert auth.extract_bearer("Bearer abc123") == "abc123"
    assert auth.extract_bearer("bearer abc123") == "abc123"
    assert auth.extract_bearer("  Bearer   abc123  ") == "abc123"


@pytest.mark.parametrize(
    "header",
    [
        None,
        "",
        "Bearer",
        "Bearer   ",
        "Basic abc123",
        "abc123",
        "Bearer abc def",
        "Bearer\tabc",
    ],
)
def test_extract_bearer_rejects_malformed_headers(header):
    assert auth.extract_bearer(header) is None


def test_check_bearer_accepts_the_matching_token():
    assert auth.check_bearer("Bearer secret-token", "secret-token") is True
    assert auth.check_bearer("bearer secret-token", "secret-token") is True


def test_check_bearer_rejects_missing_or_wrong_tokens():
    assert auth.check_bearer(None, "secret-token") is False
    assert auth.check_bearer("", "secret-token") is False
    assert auth.check_bearer("Bearer wrong", "secret-token") is False
    assert auth.check_bearer("Bearer secret-token-extended", "secret-token") is False
    assert auth.check_bearer("Basic secret-token", "secret-token") is False


def test_check_bearer_fails_closed_without_a_configured_token():
    assert auth.check_bearer("Bearer ", "") is False
    assert auth.check_bearer("Bearer anything", "") is False
    assert auth.check_bearer("Bearer None", None) is False


def test_check_bearer_handles_non_ascii_input_honestly():
    assert auth.check_bearer("Bearer tökén", "secret-token") is False


def test_is_loopback_host_accepts_only_loopback_names():
    for host in ("127.0.0.1", "localhost", "::1", " 127.0.0.1 "):
        assert auth.is_loopback_host(host) is True, host
    for host in ("0.0.0.0", "192.168.2.5", "10.0.0.1", "127.0.0.1.evil", "", None, 5):
        assert auth.is_loopback_host(host) is False, host


def test_require_loopback_host_returns_the_host_or_raises():
    assert auth.require_loopback_host("127.0.0.1") == "127.0.0.1"
    assert auth.require_loopback_host(" localhost ") == "localhost"
    with pytest.raises(ValueError):
        auth.require_loopback_host("0.0.0.0")
    with pytest.raises(ValueError):
        auth.require_loopback_host("192.168.2.60")


def test_is_loopback_peer_checks_the_peer_address_only():
    assert auth.is_loopback_peer(("127.0.0.1", 5555)) is True
    assert auth.is_loopback_peer("127.0.0.1") is True
    assert auth.is_loopback_peer(("127.1.2.3", 80)) is True
    assert auth.is_loopback_peer(("::1", 80)) is True
    assert auth.is_loopback_peer("::1") is True
    assert auth.is_loopback_peer(("192.168.1.9", 80)) is False
    assert auth.is_loopback_peer("example.com") is False
    assert auth.is_loopback_peer(("", 0)) is False
    assert auth.is_loopback_peer(None) is False


def test_token_never_appears_in_logs(tmp_path, caplog):
    caplog.set_level(logging.DEBUG)
    store_dir = tmp_path / "store"
    token = auth.ensure_token(store_dir)
    assert auth.check_bearer(f"Bearer {token}", token) is True
    assert auth.check_bearer("Bearer wrong-token", token) is False
    assert token not in caplog.text
    combined = " ".join(record.getMessage() for record in caplog.records)
    assert "daemon.token" in combined or "token" in combined
