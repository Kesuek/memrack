"""tests/daemon/test_store_migrate.py — store dir creation and the version marker."""

import json
import stat

import pytest

from daemon import store_migrate


def test_ensure_store_creates_the_store_dir_and_a_0600_marker(tmp_path):
    result = store_migrate.ensure_store(tmp_path)
    store_dir = tmp_path / "plugin-data" / "memrack"
    marker = store_dir / store_migrate.STORE_MARKER_NAME
    assert result["created"] is True
    assert result["schema"] == store_migrate.STORE_SCHEMA == 1
    assert result["store_dir"] == str(store_dir.resolve())
    assert store_dir.is_dir()
    assert marker.is_file()
    assert stat.S_IMODE(marker.stat().st_mode) == 0o600
    assert json.loads(marker.read_text(encoding="utf-8")) == {"schema": 1}


def test_ensure_store_is_idempotent_and_reports_created_once(tmp_path):
    first = store_migrate.ensure_store(tmp_path)
    marker = tmp_path / "plugin-data" / "memrack" / store_migrate.STORE_MARKER_NAME
    before = marker.read_text(encoding="utf-8")
    second = store_migrate.ensure_store(tmp_path)
    assert first["created"] is True
    assert second["created"] is False
    assert second["schema"] == 1
    assert marker.read_text(encoding="utf-8") == before


def test_read_store_version_does_not_create_anything(tmp_path):
    assert store_migrate.read_store_version(tmp_path) is None
    assert not (tmp_path / "plugin-data").exists()


def test_read_store_version_returns_the_stamped_version(tmp_path):
    store_migrate.ensure_store(tmp_path)
    assert store_migrate.read_store_version(tmp_path) == 1


@pytest.mark.parametrize("schema", [0, 2, 99, "1", None, True])
def test_ensure_store_refuses_an_unsupported_or_malformed_version(tmp_path, schema):
    store_dir = tmp_path / "plugin-data" / "memrack"
    store_dir.mkdir(parents=True)
    marker = store_dir / store_migrate.STORE_MARKER_NAME
    payload = {"schema": schema} if schema is not None else {"other": 1}
    marker.write_text(json.dumps(payload), encoding="utf-8")
    before = marker.read_text(encoding="utf-8")
    with pytest.raises(store_migrate.StoreVersionError):
        store_migrate.ensure_store(tmp_path)
    assert marker.read_text(encoding="utf-8") == before


def test_read_store_version_refuses_corrupt_markers(tmp_path):
    store_dir = tmp_path / "plugin-data" / "memrack"
    store_dir.mkdir(parents=True)
    marker = store_dir / store_migrate.STORE_MARKER_NAME
    marker.write_text("{not json", encoding="utf-8")
    with pytest.raises(store_migrate.StoreVersionError):
        store_migrate.read_store_version(tmp_path)
    marker.write_text("[1, 2]", encoding="utf-8")
    with pytest.raises(store_migrate.StoreVersionError):
        store_migrate.read_store_version(tmp_path)


def test_ensure_store_has_no_legacy_migration_path(tmp_path):
    """A pre-existing legacy db is left untouched; the marker is simply stamped."""
    store_dir = tmp_path / "plugin-data" / "memrack"
    store_dir.mkdir(parents=True)
    legacy = store_dir / "memrack.db"
    legacy.write_bytes(b"legacy-bytes-not-a-valid-rewrite-store")
    result = store_migrate.ensure_store(tmp_path)
    assert result["created"] is True
    assert legacy.read_bytes() == b"legacy-bytes-not-a-valid-rewrite-store"
    assert (store_dir / store_migrate.STORE_MARKER_NAME).is_file()
