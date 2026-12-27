"""tests/core/ltm/backends/test_state_epi.py — contract tests for the state-episodic backend (L5).

The live state.db is NEVER touched: the fixture builds a fake Hermes state.db
(messages + external-content messages_fts + epoch-float timestamps) in tmp.
"""

import re
import sqlite3

import pytest

from memrack_core.kernel.contracts import valid_ts
from memrack_core.ltm.backends.state_epi import StateEpisodicBackend, export_backend
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.conformance import assert_conformant
from memrack_core.ltm.sdk import MemrackBackend

FAKE_SCHEMA = """
CREATE TABLE messages(
  id INTEGER PRIMARY KEY, session_id TEXT, role TEXT, content TEXT,
  timestamp REAL, active INTEGER);
CREATE TABLE sessions(session_id TEXT, title TEXT);
CREATE VIRTUAL TABLE messages_fts USING fts5(
  content, content='messages', content_rowid='id');
"""

ROWS = [
    ("20261105_231913_9847ce", "user", "We deploy the IOWAP Relay Cluster on LXC 903", 1790000000.123456, 1),
    ("20261105_231913_9847ce", "assistant", "Cluster runs — relay on 192.168.2.60 reachable", 1790000001.987654, 1),
    ("20261004_111132_d1876f", "user", "NovaForge task sent to the agent", 1750000000.0, 1),
    ("20261004_111132_d1876f", "user", "Deactivated turn about the Relay Cluster", 1750000002.0, 0),
]


def _write_state_db(path, *, with_fts=True, rows=ROWS):
    db = sqlite3.connect(path)
    if with_fts:
        db.executescript(FAKE_SCHEMA)
    else:
        db.executescript(
            "CREATE TABLE messages(id INTEGER PRIMARY KEY, session_id TEXT,"
            " role TEXT, content TEXT, timestamp REAL, active INTEGER);"
        )
    for sid, role, content, ts, active in rows:
        db.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, active)"
            " VALUES(?,?,?,?,?)",
            (sid, role, content, ts, active),
        )
    if with_fts:
        db.execute("INSERT INTO sessions(session_id, title) VALUES(?,?)",
                   ("20261105_231913_9847ce", "IOWAP Relay Setup"))
        db.execute("INSERT INTO messages_fts(messages_fts) VALUES('rebuild')")
    db.commit()
    db.close()


@pytest.fixture()
def state_db(tmp_path):
    path = tmp_path / "state.db"
    _write_state_db(path)
    return path


@pytest.fixture()
def backend(state_db, tmp_path):
    b = StateEpisodicBackend()
    b.initialize(session_id="SE1", hermes_home=str(tmp_path))
    yield b
    b.shutdown()


# ── surface / card ────────────────────────────────────────────────────────────


def test_card_fields():
    e = StateEpisodicBackend()
    assert e.name == "state-episodic"
    assert e.best_for and e.limits
    assert e.search_modes == ("episodic",)
    assert e.built_in is True
    assert isinstance(e, MemrackBackend)
    assert e.card_modes() == ()  # not initialized yet: nothing is carried


def test_unimplemented_capabilities_are_absent():
    e = StateEpisodicBackend()
    for name in ("write", "put", "add_source", "ingest_status", "remove_source",
                 "touch", "tool_schemas", "handle_tool_call", "writeable", "export"):
        assert not hasattr(e, name), f"state-episodic must not expose {name}"


def test_capability_methods_callable():
    e = StateEpisodicBackend()
    for name in ("search", "get", "card_modes"):
        assert callable(getattr(e, name))


def test_factory_returns_backend():
    assert isinstance(export_backend(), StateEpisodicBackend)


# ── search ────────────────────────────────────────────────────────────────────


def test_episodic_hit_references_turn_with_iso_ts(backend):
    hits = backend.search("IOWAP Relay Cluster", "episodic", 8)
    assert len(hits) == 2
    h = hits[0]
    assert h["backend"] == "state-episodic"
    assert h["kind"] == "episodic"
    assert h["rank"] == 1
    assert h["target"].startswith("session:20261105_231913_")
    assert h["target"].endswith("#1") or h["target"].endswith("#2")
    assert valid_ts(h["ts"])
    assert isinstance(h["id"], int)
    assert h["content"].startswith("user: ") or h["content"].startswith("assistant: ")


def test_hyphen_query_survives(backend):
    hits = backend.search("IOWAP-Relay", "episodic", 8)
    assert len(hits) == 2


def test_inactive_turn_is_not_a_search_hit(backend):
    hits = backend.search("Deactivated", "episodic", 8)
    assert hits == []


def test_empty_or_tokenless_query_returns_empty(backend):
    assert backend.search("", "episodic", 8) == []
    assert backend.search("   ", "episodic", 8) == []
    assert backend.search("...", "episodic", 8) == []


def test_k_limits_hits(backend):
    assert len(backend.search("IOWAP Relay Cluster", "episodic", 1)) == 1


def test_unknown_mode_raises(backend):
    with pytest.raises(ValueError):
        backend.search("x", "vec", 8)


def test_invalid_k_raises(backend):
    for bad in (0, -1, True, "8", None):
        with pytest.raises(ValueError):
            backend.search("x", "episodic", bad)


def test_search_before_initialize_raises():
    e = StateEpisodicBackend()
    with pytest.raises(RuntimeError):
        e.search("x", "episodic", 8)


def test_read_only_connection_rejects_write(backend):
    with pytest.raises(sqlite3.OperationalError):
        backend._db.execute(
            "INSERT INTO messages(session_id, role, content, timestamp, active)"
            " VALUES('x','u','y',0,1)"
        )


# ── get ───────────────────────────────────────────────────────────────────────


def test_get_returns_full_turn_with_canonical_target(backend):
    hit = backend.search("IOWAP Relay Cluster", "episodic", 8)[0]
    doc = backend.get(hit["target"])
    assert doc is not None
    assert doc["target"] == hit["target"]
    assert doc["kind"] == "episodic"
    assert doc["rev"] is None
    assert valid_ts(doc["ts"])
    assert "IOWAP Relay Cluster" in doc["content"]
    assert doc["meta"]["session_id"] == "20261105_231913_9847ce"
    assert doc["meta"]["role"] in ("user", "assistant")
    assert doc["meta"]["active"] is True


def test_get_returns_full_message_not_the_snippet(backend):
    hit = backend.search("NovaForge", "episodic", 8)[0]
    doc = backend.get(hit["target"])
    assert doc["content"] == "NovaForge task sent to the agent"


def test_get_missing_or_malformed_targets_return_none(backend):
    assert backend.get("session:does-not-exist#1") is None
    assert backend.get("session:20261105_231913_9847ce#999999") is None
    assert backend.get("not-a-target") is None
    assert backend.get("") is None
    assert backend.get(None) is None
    assert backend.get("session:#1") is None


def test_get_reports_inactive_turn_with_meta(backend):
    doc = backend.get("session:20261004_111132_d1876f#4")
    assert doc is not None
    assert doc["meta"]["active"] is False
    assert "Deactivated" in doc["content"]


def test_get_before_initialize_raises():
    e = StateEpisodicBackend()
    with pytest.raises(RuntimeError):
        e.get("session:x#1")


# ── honest degradation ────────────────────────────────────────────────────────


def test_ready_backend_carries_mode(state_db, tmp_path):
    b = StateEpisodicBackend()
    b.initialize(session_id="SE1", hermes_home=str(tmp_path))
    try:
        assert b.card_modes() == ("episodic",)
        assert b.env_gap == ""
        card = card_for_backend(b)
        assert card.modes == ["episodic"]
        assert card.env_gap is None
    finally:
        b.shutdown()


def test_no_state_db_degrades_honestly(tmp_path):
    empty_home = tmp_path / "empty-home"
    empty_home.mkdir()
    b = StateEpisodicBackend()
    b.initialize(session_id="X", hermes_home=str(empty_home))
    assert b.card_modes() == ()
    assert "state.db" in b.env_gap
    assert b._vec_gap == b.env_gap
    card = card_for_backend(b)
    assert card.modes == []
    assert card.env_gap and "state.db" in card.env_gap
    with pytest.raises(ValueError):
        b.search("x", "episodic", 8)
    with pytest.raises(ValueError):
        b.get("session:x#1")
    b.shutdown()


def test_missing_fts_table_degrades_honestly(tmp_path):
    _write_state_db(tmp_path / "state.db", with_fts=False)
    b = StateEpisodicBackend()
    b.initialize(session_id="X", hermes_home=str(tmp_path))
    assert b.card_modes() == ()
    assert "messages_fts" in b.env_gap
    b.shutdown()


def test_provider_config_state_db_override(tmp_path):
    other = tmp_path / "elsewhere"
    other.mkdir()
    db_path = other / "custom-state.db"
    _write_state_db(db_path)
    b = StateEpisodicBackend()
    b.initialize(
        session_id="X",
        hermes_home=str(tmp_path),
        provider_config={"state_db": str(db_path)},
    )
    try:
        assert b.card_modes() == ("episodic",)
        hits = b.search("NovaForge", "episodic", 8)
        assert len(hits) == 1
    finally:
        b.shutdown()


def test_default_hermes_home_is_used_when_unset(tmp_path, monkeypatch):
    home = tmp_path / "fake-home"
    home.mkdir()
    _write_state_db(home / "state.db")
    monkeypatch.setenv("HERMES_HOME", str(home))
    b = StateEpisodicBackend()
    b.initialize(session_id="X")
    try:
        assert b.card_modes() == ("episodic",)
    finally:
        b.shutdown()


def test_shutdown_closes_connection(backend):
    assert backend._db is not None
    backend.shutdown()
    assert backend._db is None
    assert backend.card_modes() == ()
    with pytest.raises(RuntimeError):
        backend.search("x", "episodic", 8)


def test_initialize_is_idempotent(state_db, tmp_path):
    b = StateEpisodicBackend()
    b.initialize(session_id="SE1", hermes_home=str(tmp_path))
    first = b._db
    b.initialize(session_id="SE1", hermes_home=str(tmp_path))
    try:
        assert b._db is not None and b._db is not first
        assert len(b.search("NovaForge", "episodic", 8)) == 1
    finally:
        b.shutdown()


def test_conformance_passes():
    assert_conformant(StateEpisodicBackend())


def test_db_path_reported_only_when_present(tmp_path):
    b = StateEpisodicBackend()
    assert b.db_path is None
    b.initialize(session_id="X", hermes_home=str(tmp_path))
    try:
        assert b.db_path == (tmp_path / "state.db").resolve()
    finally:
        b.shutdown()


def test_hit_content_length_is_bounded(backend):
    hits = backend.search("IOWAP Relay Cluster", "episodic", 8)
    assert all(len(h["content"]) <= 320 for h in hits)
    assert re.match(r"^(user|assistant): ", hits[0]["content"])
