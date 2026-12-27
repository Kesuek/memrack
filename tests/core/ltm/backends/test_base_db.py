"""tests/core/ltm/backends/test_base_db.py — contract tests for the base-db backend (L2)."""

import hashlib
import json
import logging
import sqlite3
import threading
from pathlib import Path

import pytest

from memrack_core.kernel.contracts import utc_now_iso, valid_ts
from memrack_core.kernel.paths import PathLawError, scope_paths
from memrack_core.ltm.backends import base_db as base_db_module
from memrack_core.ltm.backends.base_db import BaseDbBackend
from memrack_core.ltm.sdk import MemrackBackend


def _mode(path):
    return path.stat().st_mode & 0o777


@pytest.fixture()
def backend(tmp_path):
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(tmp_path))
    yield b
    b.shutdown()


# ── surface / card ────────────────────────────────────────────────────────────


def test_card_fields():
    e = BaseDbBackend()
    assert e.name == "base-db"
    assert e.best_for and e.limits
    assert e.search_modes == ("fts", "pointers")
    assert "vec" not in e.search_modes
    assert e.built_in is True
    assert e.card_modes() == ("fts", "pointers")


def test_no_legacy_writeable_flag_or_export():
    e = BaseDbBackend()
    assert not hasattr(e, "writeable")
    assert not hasattr(e, "export")


def test_unimplemented_capabilities_are_absent():
    e = BaseDbBackend()
    for name in ("put", "add_source", "ingest_status", "remove_source",
                 "tool_schemas", "handle_tool_call"):
        assert not hasattr(e, name), f"base-db must not expose {name}"


def test_subclasses_sdk_and_capability_methods_callable():
    e = BaseDbBackend()
    assert isinstance(e, MemrackBackend)
    for name in ("get", "write", "touch", "write_pointer", "card_modes"):
        assert callable(getattr(e, name))


# ── lifecycle / paths / schema ────────────────────────────────────────────────


def test_db_path_none_before_initialize():
    b = BaseDbBackend()
    assert b.db_path is None
    assert b._db is None


def test_initialize_creates_schema(backend):
    conn = sqlite3.connect(str(backend.db_path))
    try:
        names = {
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type IN ('table', 'index')"
            )
        }
        assert {"facts", "pointers", "facts_fts", "pointers_fts", "fa_hash"} <= names
        fact_cols = [r[1] for r in conn.execute("PRAGMA table_info(facts)")]
        assert fact_cols == [
            "id", "ts", "kind", "content", "target", "source", "session_id",
            "hash", "hits", "meta",
        ]
        pointer_cols = [r[1] for r in conn.execute("PRAGMA table_info(pointers)")]
        assert pointer_cols == ["id", "subject", "location", "kind", "ts", "checked"]
    finally:
        conn.close()


def test_initialize_uses_kernel_default_home_when_missing(tmp_path, monkeypatch):
    monkeypatch.setenv("HERMES_HOME", str(tmp_path / "hh"))
    b = BaseDbBackend()
    b.initialize(session_id="S1")
    try:
        expected = scope_paths(tmp_path / "hh").memrack_db
        assert b.db_path == expected
        assert expected.is_file()
    finally:
        b.shutdown()


def test_initialize_enables_wal_and_busy_timeout(backend):
    conn = sqlite3.connect(str(backend.db_path))
    try:
        assert conn.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
    finally:
        conn.close()
    assert backend._db.execute("PRAGMA busy_timeout").fetchone()[0] == 3000


def test_db_file_mode_0600_and_store_dir_0700(backend):
    store_dir = backend.db_path.parent
    assert _mode(store_dir) == 0o700
    assert _mode(backend.db_path) == 0o600


def test_facts_persist_across_reinitialize(tmp_path):
    home = str(tmp_path)
    first = BaseDbBackend()
    first.initialize(session_id="S1", hermes_home=home)
    target = first.write("explicit", "a persisted fact")["target"]
    first.shutdown()

    second = BaseDbBackend()
    second.initialize(session_id="S2", hermes_home=home)
    try:
        assert second.get(target)["content"] == "a persisted fact"
    finally:
        second.shutdown()


def test_shutdown_clears_connection_and_blocks_reads(backend):
    path = backend.db_path
    target = backend.write("explicit", "still on disk")["target"]
    backend.shutdown()
    assert backend._db is None
    assert backend.db_path == path
    with pytest.raises(RuntimeError):
        backend.get(target)


# ── write: stored / dedupe / validation ───────────────────────────────────────


def test_write_returns_stored_shape(backend):
    out = backend.write("explicit", "the relay runs on port 443")
    assert out["status"] == "stored"
    assert isinstance(out["id"], int) and out["id"] > 0
    assert out["target"] == f"base-db:{out['id']}"
    assert valid_ts(out["ts"])


def test_write_and_dedupe(backend):
    first = backend.write("explicit", "HA Token rotiert 2026-11")
    second = backend.write("explicit", "HA Token rotiert 2026-11")
    assert first["status"] == "stored"
    assert second["status"] == "duplicate"
    assert second["id"] == first["id"]
    assert second["target"] == first["target"]
    assert second["ts"] == first["ts"]


def test_write_rejects_empty_content(backend):
    for empty in ("", "   ", "\t\n ", None):
        with pytest.raises(ValueError):
            backend.write("explicit", empty)


def test_write_rejects_unknown_kind(backend):
    for kind in ("note", "episodic", "", "curated-extra"):
        with pytest.raises(ValueError):
            backend.write(kind, "some content")


def test_write_normalizes_legacy_curation_kind(backend):
    out = backend.write("curation", "legacy kind fact")
    assert out["status"] == "stored"
    conn = sqlite3.connect(str(backend.db_path))
    try:
        kind = conn.execute("SELECT kind FROM facts WHERE id=?", (out["id"],)).fetchone()[0]
    finally:
        conn.close()
    assert kind == "curated"


def test_write_strips_content_and_hashes_stripped_value(backend):
    out = backend.write("explicit", "  spaced out fact  ")
    assert backend.get(out["target"])["content"] == "spaced out fact"
    dup = backend.write("explicit", "spaced out fact")
    assert dup["status"] == "duplicate" and dup["id"] == out["id"]


def test_write_stores_tags_in_meta(backend):
    tagged = backend.write("curated", "tagged fact", tags=["alpha", "beta"])
    untagged = backend.write("explicit", "untagged fact")
    conn = sqlite3.connect(str(backend.db_path))
    try:
        tagged_meta = conn.execute(
            "SELECT meta FROM facts WHERE id=?", (tagged["id"],)
        ).fetchone()[0]
        untagged_meta = conn.execute(
            "SELECT meta FROM facts WHERE id=?", (untagged["id"],)
        ).fetchone()[0]
    finally:
        conn.close()
    assert json.loads(tagged_meta) == {"tags": ["alpha", "beta"]}
    assert json.loads(untagged_meta) == {"tags": []}


def test_target_hint_is_honored(backend):
    out = backend.write("explicit", "hinted fact", target_hint="custom:fact-1")
    assert out["status"] == "stored"
    assert out["target"] == "custom:fact-1"
    got = backend.get("custom:fact-1")
    assert got["target"] == "custom:fact-1"
    assert got["content"] == "hinted fact"


def test_target_hint_discarded_on_duplicate_reports_effective_target(backend):
    first = backend.write("explicit", "dupe fact", target_hint="custom:first")
    second = backend.write("explicit", "dupe fact", target_hint="custom:second")
    assert first["status"] == "stored"
    assert second["status"] == "duplicate"
    assert second["target"] == "custom:first"
    assert backend.get("custom:second") is None
    assert backend.get("custom:first")["content"] == "dupe fact"
    conn = sqlite3.connect(str(backend.db_path))
    try:
        assert conn.execute("SELECT COUNT(*) FROM facts").fetchone()[0] == 1
    finally:
        conn.close()


# ── write_pointer ─────────────────────────────────────────────────────────────


def test_write_pointer_validation(backend):
    for subject, location in (("", "loc"), ("subj", ""), ("   ", "loc"), ("subj", "  ")):
        with pytest.raises(ValueError):
            backend.write_pointer(subject, location)


# ── get ───────────────────────────────────────────────────────────────────────


def test_get_fact_roundtrip(backend):
    out = backend.write("explicit", "Relay LXC 903 auf 192.168.2.60")
    got = backend.get(out["target"])
    assert got == {
        "target": out["target"],
        "kind": "fact",
        "content": "Relay LXC 903 auf 192.168.2.60",
        "rev": None,
        "ts": out["ts"],
        "hits": 0,
    }


def test_get_pointer_roundtrip(backend):
    location = "~/wiki/main/entities/iowap-relay.md"
    backend.write_pointer("Relay", location, kind="wiki")
    got = backend.get(f"pointer:{location}")
    assert got["target"] == f"pointer:{location}"
    assert got["kind"] == "pointer"
    assert got["content"] == f"Relay -> {location}"
    assert got["rev"] is None
    assert valid_ts(got["ts"])
    assert got["hits"] == 0


def test_get_unknown_target_returns_none(backend):
    for target in ("base-db:99999", "pointer:/no/such/place.md", "nonsense", "", None):
        assert backend.get(target) is None


def test_get_base_db_target_falls_back_to_row_id(backend):
    content = "row without target"
    conn = sqlite3.connect(str(backend.db_path))
    try:
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,NULL,?,?,?,0,?)",
            (
                utc_now_iso(),
                "explicit",
                content,
                "write",
                "",
                hashlib.sha256(content.encode("utf-8")).hexdigest(),
                "{}",
            ),
        )
        rowid = cur.lastrowid
        conn.commit()
    finally:
        conn.close()
    got = backend.get(f"base-db:{rowid}")
    assert got is not None
    assert got["target"] == f"base-db:{rowid}"
    assert got["content"] == content
    assert got["kind"] == "fact"


# ── touch ─────────────────────────────────────────────────────────────────────


def test_touch_increments_hits(backend):
    out = backend.write("explicit", "Hit-me")
    assert backend.touch([out["id"], out["id"]]) == 2
    assert backend.get(out["target"])["hits"] == 2


def test_touch_ignores_non_int_and_counts_changed_rows(backend):
    out = backend.write("explicit", "counted fact")
    assert backend.touch([out["id"], "7", None, 3.5]) == 1
    assert backend.touch([999999]) == 0
    assert backend.get(out["target"])["hits"] == 1


# ── search: fts ───────────────────────────────────────────────────────────────


def test_search_is_a_callable_capability():
    assert callable(getattr(BaseDbBackend(), "search"))


def test_search_fts_hit_shape_and_miss(backend):
    out = backend.write("explicit", "Relay LXC 903 auf 192.168.2.60")
    hits = backend.search("Relay", "fts", 8)
    assert len(hits) == 1
    hit = hits[0]
    assert set(hit) == {"backend", "kind", "id", "rank", "content", "target", "ts", "hits"}
    assert hit["backend"] == "base-db"
    assert hit["kind"] == "fact"
    assert hit["id"] == out["id"]
    assert hit["rank"] == 1
    assert hit["content"] == "Relay LXC 903 auf 192.168.2.60"
    assert hit["target"] == out["target"]
    assert hit["ts"] == out["ts"]
    assert hit["hits"] == 0
    assert backend.search("Mondlandung", "fts", 8) == []


def test_search_fts_respects_k(backend):
    for i in range(5):
        backend.write("explicit", f"alpha fact number {i}")
    hits = backend.search("alpha", "fts", 3)
    assert len(hits) == 3
    assert [h["rank"] for h in hits] == [1, 2, 3]


def test_search_fts_tokens_are_or_linked(backend):
    backend.write("explicit", "alpha beta gamma")
    hits = backend.search("alpha zzzunmatched", "fts", 8)
    assert [h["content"] for h in hits] == ["alpha beta gamma"]


def test_search_fts_quotes_hyphen_and_colon_tokens(backend):
    backend.write("explicit", "Hit-me at 10:30 on http://relay")
    assert len(backend.search("Hit-me", "fts", 8)) == 1
    assert len(backend.search("10:30", "fts", 8)) == 1
    assert len(backend.search("http://relay", "fts", 8)) == 1


def test_search_fts_real_column_filter_passthrough(backend):
    backend.write("explicit", "Relay LXC 903")
    assert len(backend.search("content:Relay", "fts", 8)) == 1
    # unknown prefix is not a column filter — tokenized and quoted, never a crash
    assert backend.search("bogus:nomatch", "fts", 8) == []


# ── search: pointers ──────────────────────────────────────────────────────────


def test_search_pointers_hit_shape(backend):
    location = "~/wiki/main/entities/iowap-relay.md"
    backend.write_pointer("Relay", location, kind="wiki")
    hits = backend.search("Relay", "pointers", 8)
    assert len(hits) == 1
    hit = hits[0]
    assert set(hit) == {"backend", "kind", "rank", "content", "target", "ts"}
    assert hit["backend"] == "base-db"
    assert hit["kind"] == "pointer"
    assert hit["rank"] == 1
    assert hit["content"] == f"Relay -> {location}"
    assert hit["target"] == f"pointer:{location}"
    assert valid_ts(hit["ts"])
    assert backend.search("Mondlandung", "pointers", 8) == []


def test_search_pointers_column_filter_passthrough(backend):
    backend.write_pointer("Relay LXC", "~/wiki/main/relay.md", kind="wiki")
    assert len(backend.search("subject:Relay", "pointers", 8)) == 1
    assert len(backend.search("location:relay", "pointers", 8)) == 1
    assert backend.search("bogus:nomatch", "pointers", 8) == []


def test_search_pointers_tokens_are_and_within_one_column(backend):
    backend.write_pointer("Relay LXC", "~/wiki/main/relay.md", kind="wiki")
    assert len(backend.search("Relay LXC", "pointers", 8)) == 1
    # tokens do not smear across columns — subject alone lacks "Mondlandung"
    assert backend.search("Relay Mondlandung", "pointers", 8) == []


def test_search_pointers_matches_location_tokens(backend):
    location = "~/wiki/main/relay.md"
    backend.write_pointer("Wiki entry", location, kind="wiki")
    hits = backend.search("relay", "pointers", 8)
    assert len(hits) == 1
    assert hits[0]["target"] == f"pointer:{location}"


# ── search: modes, empty query, fallback ──────────────────────────────────────


def test_search_unknown_mode_raises_with_mode_list(backend):
    with pytest.raises(ValueError) as excinfo:
        backend.search("x", "nonsense", 8)
    message = str(excinfo.value)
    assert "nonsense" in message
    assert "fts" in message and "pointers" in message


def test_search_empty_query_returns_no_hits(backend):
    backend.write("explicit", "alpha fact")
    backend.write_pointer("Alpha", "~/wiki/alpha.md")
    for mode in ("fts", "pointers"):
        assert backend.search("", mode, 8) == []
        assert backend.search("   \t\n ", mode, 8) == []
        assert backend.search("!!!", mode, 8) == []


def test_search_fts_falls_back_to_quoted_phrase_on_match_error(backend, monkeypatch):
    backend.write("explicit", "Relay LXC 903")
    monkeypatch.setattr(base_db_module, "_safe_match", lambda query, columns: '"unterminated')
    hits = backend.search("Relay LXC", "fts", 8)
    assert [h["content"] for h in hits] == ["Relay LXC 903"]


def test_search_pointers_falls_back_to_quoted_phrase_on_match_error(backend, monkeypatch):
    location = "~/wiki/main/relay.md"
    backend.write_pointer("Relay LXC", location, kind="wiki")
    monkeypatch.setattr(base_db_module, "_safe_match", lambda query, columns: '"unterminated')
    hits = backend.search("Relay LXC", "pointers", 8)
    assert len(hits) == 1
    assert hits[0]["target"] == f"pointer:{location}"


def test_search_fallback_failure_returns_empty_and_logs(backend, monkeypatch, caplog):
    class _BrokenDb:
        def execute(self, *args, **kwargs):
            raise sqlite3.OperationalError("fts engine unavailable")

        def close(self):
            return None

    backend.write("explicit", "Relay LXC 903")
    monkeypatch.setattr(backend, "_db", _BrokenDb())
    with caplog.at_level(logging.ERROR, logger="memrack.ltm.base_db"):
        assert backend.search("Relay", "fts", 8) == []
    messages = [r.getMessage() for r in caplog.records]
    assert any("unusable" in m for m in messages)


def test_search_reports_heat_after_touch(backend):
    out = backend.write("explicit", "heat measured")
    backend.touch([out["id"]])
    hits = backend.search("heat", "fts", 8)
    assert hits[0]["hits"] == 1


# ── provider hooks ────────────────────────────────────────────────────────────


def test_hooks_are_noops():
    b = BaseDbBackend()
    assert b.on_turn("user says hi", "assistant answers") is None
    assert b.on_session_end([]) is None
    assert b.prefetch("anything") == ""
    assert b.system_prompt_block() == ""


def test_turns_are_never_copied(backend):
    assert backend.on_turn("user says hi", "assistant answers", session_id="S1") is None
    assert backend.search("user says hi", "fts", 8) == []


# ── on_memory_write mirror law ────────────────────────────────────────────────


def test_mirror_add_uses_per_entry_target(backend):
    out = backend.on_memory_write("add", "memory", "the user likes sqlite", session_id="S1")
    assert out["status"] == "stored"
    expected = "builtin:memory#" + hashlib.sha256(b"the user likes sqlite").hexdigest()[:8]
    assert out["target"] == expected


def test_mirror_add_is_searchable(backend):
    backend.on_memory_write("add", "memory", "the user likes sqlite", session_id="S1")
    hits = backend.search("the user likes sqlite", "fts", 8)
    assert hits and hits[0]["target"].startswith("builtin:memory#")
    assert backend.get(hits[0]["target"])["content"] == "the user likes sqlite"


def test_mirror_target_defaults_to_memory(backend):
    out = backend.on_memory_write("add", "", "the user likes targetless writes", session_id="S1")
    assert out["status"] == "stored"
    assert out["target"].startswith("builtin:memory#")


def test_mirror_tags_follow_action(backend):
    add = backend.on_memory_write("add", "memory", "plain add", session_id="S1")
    patch = backend.on_memory_write("patch", "memory", "patched entry", session_id="S1")
    conn = sqlite3.connect(str(backend.db_path))
    try:
        add_meta = conn.execute("SELECT meta FROM facts WHERE id=?", (add["id"],)).fetchone()[0]
        patch_meta = conn.execute("SELECT meta FROM facts WHERE id=?", (patch["id"],)).fetchone()[0]
    finally:
        conn.close()
    assert json.loads(add_meta) == {"tags": []}
    assert json.loads(patch_meta) == {"tags": ["patch"]}


def test_mirror_patch_removes_previous_content(backend):
    backend.on_memory_write("add", "memory", "the user prefers tea", session_id="S1")
    out = backend.on_memory_write(
        "patch", "memory", "the user prefers coffee",
        metadata={"previous_content": "the user prefers tea"}, session_id="S1",
    )
    expected = "builtin:memory#" + hashlib.sha256(b"the user prefers coffee").hexdigest()[:8]
    assert out["status"] == "stored"
    assert out["target"] == expected
    hits = backend.search("prefers", "fts", 8)
    assert [h["content"] for h in hits] == ["the user prefers coffee"]


def test_mirror_replace_removes_previous_content(backend):
    backend.on_memory_write("add", "memory", "the user lives in Leipzig", session_id="S1")
    out = backend.on_memory_write(
        "replace", "memory", "the user lives in Dresden",
        metadata={"previous_content": "the user lives in Leipzig"}, session_id="S1",
    )
    assert out["status"] == "stored"
    hits = backend.search("the user lives", "fts", 8)
    assert [h["content"] for h in hits] == ["the user lives in Dresden"]


def test_mirror_patch_without_previous_keeps_old_entry(backend):
    first = backend.on_memory_write("add", "memory", "the user owns a cat", session_id="S1")
    second = backend.on_memory_write("patch", "memory", "the user owns a dog", session_id="S1")
    assert first["status"] == "stored"
    assert second["status"] == "stored"
    hits = backend.search("the user owns", "fts", 8)
    assert {h["content"] for h in hits} == {"the user owns a cat", "the user owns a dog"}


def test_mirror_remove_exact_content(backend):
    backend.on_memory_write("add", "memory", "to be removed", session_id="S1")
    out = backend.on_memory_write("remove", "memory", "to be removed", session_id="S1")
    assert out["status"] == "removed"
    assert out["removed"] == 1
    assert out["match"] == "exact"
    assert backend.search("to be removed", "fts", 8) == []


def test_mirror_remove_prefers_previous_content(backend):
    backend.on_memory_write("add", "memory", "old entry text", session_id="S1")
    out = backend.on_memory_write(
        "remove", "memory", "different content",
        metadata={"previous_content": "old entry text"}, session_id="S1",
    )
    assert out["status"] == "removed"
    assert out["removed"] == 1
    assert backend.search("old entry", "fts", 8) == []
    assert backend.search("different content", "fts", 8) == []


def test_mirror_remove_exact_keeps_siblings(backend):
    backend.on_memory_write("add", "memory", "to be removed", session_id="S1")
    backend.on_memory_write("add", "memory", "to be removed soon", session_id="S1")
    out = backend.on_memory_write("remove", "memory", "to be removed", session_id="S1")
    assert out["status"] == "removed"
    assert out["removed"] == 1
    assert out["match"] == "exact"
    remaining = backend.search("removed", "fts", 8)
    assert [h["content"] for h in remaining] == ["to be removed soon"]


def test_mirror_remove_ambiguous_substring_removes_nothing(backend):
    backend.on_memory_write("add", "memory", "the user likes strong tea", session_id="S1")
    backend.on_memory_write("add", "memory", "the user likes strong coffee", session_id="S1")
    out = backend.on_memory_write("remove", "memory", "likes strong", session_id="S1")
    assert out["status"] == "ambiguous"
    assert out["match"] == "substring"
    assert out["removed"] == 0
    assert out["rows"] == []
    assert len(out["candidates"]) == 2
    for candidate in out["candidates"]:
        assert set(candidate) == {"id", "target", "snippet"}
        assert candidate["target"].startswith("builtin:memory#")
    assert len(backend.search("strong", "fts", 8)) == 2


def test_mirror_remove_not_found(backend):
    out = backend.on_memory_write("remove", "memory", "never stored anywhere", session_id="S1")
    assert out["status"] == "not_found"
    assert out["removed"] == 0
    assert out["rows"] == []


def test_mirror_remove_empty_needle_not_found(backend):
    out = backend.on_memory_write("remove", "memory", "   ", session_id="S1")
    assert out["status"] == "not_found"
    assert out["match"] == "none"


def test_mirror_unknown_action_ignored(backend):
    out = backend.on_memory_write("frobnicate", "memory", "x", session_id="S1")
    assert out["status"] == "ignored"
    assert "frobnicate" in out["reason"]


# ── review fix regressions: transactions ──────────────────────────────────────


def _deny_fts_insert_authorizer(conn):
    def _auth(action, arg1, _arg2, _dbname, _source):
        if action == sqlite3.SQLITE_INSERT and isinstance(arg1, str) and arg1.startswith("facts_fts"):
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_auth)
    return _auth


def _gate_fts_insert_authorizer(conn, entered, release):
    def _auth(action, arg1, _arg2, _dbname, _source):
        if action == sqlite3.SQLITE_INSERT and isinstance(arg1, str) and arg1.startswith("facts_fts"):
            entered.set()
            release.wait(5.0)
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_auth)
    return _auth


def _raw_contents(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return [r[0] for r in conn.execute("SELECT content FROM facts ORDER BY id")]
    finally:
        conn.close()


def test_duplicate_write_leaves_no_open_transaction_and_second_writer_succeeds(tmp_path):
    home = str(tmp_path)
    first = BaseDbBackend()
    first.initialize(session_id="S1", hermes_home=home)
    second = None
    try:
        a = first.write("explicit", "shared dedupe fact")
        dup = first.write("explicit", "shared dedupe fact")
        assert dup["status"] == "duplicate" and dup["id"] == a["id"]
        assert first._db.in_transaction is False
        # a concurrent writer on a second connection/backend must not hit a lock
        second = BaseDbBackend()
        second.initialize(session_id="S2", hermes_home=home)
        out = second.write("explicit", "second writer fact")
        assert out["status"] == "stored"
        assert first._db.in_transaction is False
        assert second._db.in_transaction is False
    finally:
        if second is not None:
            second.shutdown()
        first.shutdown()


def test_fts_insert_failure_rolls_back_fact_and_reopen_is_consistent(tmp_path):
    home = str(tmp_path)
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=home)
    try:
        _deny_fts_insert_authorizer(b._db)
        with pytest.raises(sqlite3.DatabaseError):
            b.write("explicit", "must not survive", target_hint="custom:faulty")
        assert b._db.in_transaction is False
        assert b.get("custom:faulty") is None
        assert b.search("must not survive", "fts", 8) == []
        b._db.set_authorizer(None)

        ok = b.write("explicit", "later healthy fact")
        assert ok["status"] == "stored"
    finally:
        b.shutdown()

    reopened = BaseDbBackend()
    reopened.initialize(session_id="S2", hermes_home=home)
    try:
        assert reopened.get("custom:faulty") is None
        assert reopened.search("must not survive", "fts", 8) == []
        assert [h["content"] for h in reopened.search("healthy", "fts", 8)] == [
            "later healthy fact"
        ]
        assert _raw_contents(reopened.db_path) == ["later healthy fact"]
    finally:
        reopened.shutdown()


# ── review fix regressions: mirror patch/replace atomicity ────────────────────


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_invalid_content_keeps_previous_fact(backend, action):
    backend.on_memory_write("add", "memory", "old durable text", session_id="S1")
    with pytest.raises(ValueError):
        backend.on_memory_write(
            action, "memory", " ", metadata={"previous_content": "old durable text"},
            session_id="S1",
        )
    hits = backend.search("durable", "fts", 8)
    assert [h["content"] for h in hits] == ["old durable text"]
    assert backend.get(hits[0]["target"])["content"] == "old durable text"


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_index_failure_rolls_back_previous_fact(backend, action):
    backend.on_memory_write("add", "memory", "old durable text", session_id="S1")
    _deny_fts_insert_authorizer(backend._db)
    with pytest.raises(sqlite3.DatabaseError):
        backend.on_memory_write(
            action, "memory", "new durable text",
            metadata={"previous_content": "old durable text"}, session_id="S1",
        )
    backend._db.set_authorizer(None)
    assert backend._db.in_transaction is False
    assert [h["content"] for h in backend.search("durable", "fts", 8)] == [
        "old durable text"
    ]
    assert _raw_contents(backend.db_path) == ["old durable text"]


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_readers_never_see_intermediate_state(backend, action):
    backend.on_memory_write("add", "memory", "old durable text", session_id="S1")
    entered = threading.Event()
    release = threading.Event()
    _gate_fts_insert_authorizer(backend._db, entered, release)
    box = {}

    def _run():
        try:
            box["out"] = backend.on_memory_write(
                action, "memory", "new durable text",
                metadata={"previous_content": "old durable text"}, session_id="S1",
            )
        except BaseException as exc:  # pragma: no cover - asserted below
            box["error"] = exc

    worker = threading.Thread(target=_run)
    worker.start()
    try:
        assert entered.wait(5.0)
        # separate connection must still see the committed old state only
        assert _raw_contents(backend.db_path) == ["old durable text"]
    finally:
        release.set()
        worker.join(5.0)
    assert "error" not in box, box.get("error")
    assert box["out"]["status"] == "stored"
    assert _raw_contents(backend.db_path) == ["new durable text"]


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_ambiguous_previous_does_not_store_or_delete(backend, action):
    backend.on_memory_write("add", "memory", "first shared old entry", session_id="S1")
    backend.on_memory_write("add", "memory", "second shared old entry", session_id="S1")
    out = backend.on_memory_write(
        action, "memory", "new replacement",
        metadata={"previous_content": "shared old"}, session_id="S1",
    )
    assert out["status"] == "ambiguous"
    assert out["removed"] == 0
    assert len(out["candidates"]) == 2
    assert {h["content"] for h in backend.search("shared old", "fts", 8)} == {
        "first shared old entry",
        "second shared old entry",
    }
    assert backend.search("new replacement", "fts", 8) == []


# ── review fix regressions: mirror remove scoping ─────────────────────────────


def test_mirror_remove_does_not_delete_other_source_fact(backend):
    backend.on_memory_write("add", "profile", "unique profile entry", session_id="S1")
    out = backend.on_memory_write("remove", "memory", "unique profile entry", session_id="S1")
    assert out["status"] == "not_found"
    assert out["removed"] == 0
    hits = backend.search("unique profile", "fts", 8)
    assert [h["content"] for h in hits] == ["unique profile entry"]
    assert backend.get(hits[0]["target"])["content"] == "unique profile entry"


def test_mirror_remove_colliding_explicit_target_keeps_unrelated_fact(backend):
    mirror = backend.on_memory_write("add", "memory", "mirror entry alpha", session_id="S1")
    other = backend.write(
        "explicit", "unrelated explicit beta", target_hint=mirror["target"]
    )
    assert other["target"] != mirror["target"]
    out = backend.on_memory_write("remove", "memory", "mirror entry alpha", session_id="S1")
    assert out["status"] == "removed" and out["removed"] == 1
    assert backend.search("mirror entry alpha", "fts", 8) == []
    hits = backend.search("unrelated explicit beta", "fts", 8)
    assert [h["content"] for h in hits] == ["unrelated explicit beta"]
    assert backend.get(hits[0]["target"])["content"] == "unrelated explicit beta"


def test_mirror_remove_ambiguous_exact_target_deletes_nothing(backend):
    mirror = backend.on_memory_write("add", "memory", "dual entry content", session_id="S1")
    conn = sqlite3.connect(str(backend.db_path))
    try:
        clash = "explicit colliding content"
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", clash, mirror["target"], "write", "S1",
                hashlib.sha256(clash.encode("utf-8")).hexdigest(), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, clash)
        )
        conn.commit()
    finally:
        conn.close()
    out = backend.on_memory_write("remove", "memory", "dual entry content", session_id="S1")
    # the unowned explicit row sharing the target string is never a candidate
    assert out["status"] == "removed"
    assert out["match"] == "exact"
    assert out["removed"] == 1
    assert _raw_contents(backend.db_path) == ["explicit colliding content"]


def test_mirror_remove_substring_is_scoped_to_source(backend):
    backend.on_memory_write("add", "memory", "the user likes strong tea", session_id="S1")
    backend.on_memory_write("add", "profile", "the user likes strong coffee", session_id="S1")
    out = backend.on_memory_write("remove", "memory", "likes strong", session_id="S1")
    assert out["status"] == "removed" and out["removed"] == 1
    hits = backend.search("strong", "fts", 8)
    assert [h["content"] for h in hits] == ["the user likes strong coffee"]


def test_mirror_remove_ignores_explicit_fact_with_same_substring(backend):
    backend.write("explicit", "explicit note with needle text")
    out = backend.on_memory_write("remove", "memory", "needle text", session_id="S1")
    assert out["status"] == "not_found" and out["removed"] == 0
    assert [h["content"] for h in backend.search("needle", "fts", 8)] == [
        "explicit note with needle text"
    ]


def test_mirror_remove_respects_global_content_dedupe(backend):
    backend.on_memory_write("add", "profile", "shared content dedupe", session_id="S1")
    dup = backend.on_memory_write("add", "memory", "shared content dedupe", session_id="S1")
    assert dup["status"] == "duplicate"
    assert dup["target"].startswith("builtin:profile#")
    # removing memory drops only memory's ownership; profile still owns the fact
    out = backend.on_memory_write("remove", "memory", "shared content dedupe", session_id="S1")
    assert out["status"] == "removed" and out["removed"] == 1
    assert _raw_contents(backend.db_path) == ["shared content dedupe"]
    assert [h["content"] for h in backend.search("shared content", "fts", 8)] == [
        "shared content dedupe"
    ]
    out_profile = backend.on_memory_write(
        "remove", "profile", "shared content dedupe", session_id="S1"
    )
    assert out_profile["status"] == "removed" and out_profile["removed"] == 1
    assert _raw_contents(backend.db_path) == []


def test_mirror_remove_finds_legacy_entry_target(backend):
    content = "legacy mirrored entry"
    target = "builtin:memory#" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    conn = sqlite3.connect(str(backend.db_path))
    try:
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", content, target, "write", "S1",
                hashlib.sha256(content.encode("utf-8")).hexdigest(), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, content)
        )
        conn.commit()
    finally:
        conn.close()
    out = backend.on_memory_write("remove", "memory", content, session_id="S1")
    assert out["status"] == "removed" and out["removed"] == 1
    assert out["match"] == "exact"
    assert _raw_contents(backend.db_path) == []


# ── review fix regressions: collision-safe targets ────────────────────────────


def test_write_target_hint_collision_returns_unique_targets(backend):
    first = backend.write("explicit", "alpha same target fact", target_hint="same:target")
    second = backend.write("explicit", "beta same target fact", target_hint="same:target")
    assert first["target"] == "same:target"
    assert second["target"] != first["target"]
    assert backend.get(first["target"])["content"] == "alpha same target fact"
    assert backend.get(second["target"])["content"] == "beta same target fact"
    hits = backend.search("same target", "fts", 8)
    assert len(hits) == 2
    for hit in hits:
        assert backend.get(hit["target"])["content"] == hit["content"]


def test_write_target_hint_reserved_namespaces_are_ignored(backend):
    pointer_like = backend.write(
        "explicit", "pointer prefix fact", target_hint="pointer:unoccupied"
    )
    assert pointer_like["target"] != "pointer:unoccupied"
    assert backend.get(pointer_like["target"])["content"] == "pointer prefix fact"
    assert backend.get("pointer:unoccupied") is None

    id_like = backend.write(
        "explicit", "base db prefix fact", target_hint="base-db:99999"
    )
    assert id_like["target"] != "base-db:99999"
    assert backend.get(id_like["target"])["content"] == "base db prefix fact"
    assert backend.get("base-db:99999") is None


def test_pointer_duplicate_locations_get_unique_resolvable_targets(backend):
    location = "~/wiki/shared.md"
    backend.write_pointer("Alpha", location, kind="wiki")
    backend.write_pointer("Beta", location, kind="wiki")
    hits = backend.search("shared", "pointers", 8)
    assert len(hits) == 2
    targets = [h["target"] for h in hits]
    assert len(set(targets)) == 2
    for hit in hits:
        got = backend.get(hit["target"])
        assert got is not None
        assert got["content"] == hit["content"]
    legacy = backend.get(f"pointer:{location}")
    assert legacy is not None and legacy["content"].startswith("Alpha -> ")


def test_pointer_target_disambiguation_avoids_location_collision(backend):
    location = "loc.md"
    backend.write_pointer("First", location)
    backend.write_pointer("Second", location)
    backend.write_pointer("Third", f"{location}#2")
    hits = backend.search("Second", "pointers", 8)
    assert len(hits) == 1
    hit = hits[0]
    assert hit["target"] != f"pointer:{location}"
    assert backend.get(hit["target"])["content"] == f"Second -> {location}"
    third = backend.search("Third", "pointers", 8)[0]
    assert backend.get(third["target"])["content"] == f"Third -> {location}#2"


def test_pointer_location_with_hash_digits_roundtrips(backend):
    location = "wiki/page.md#section"
    backend.write_pointer("Doc", location)
    hits = backend.search("section", "pointers", 8)
    assert [h["target"] for h in hits] == [f"pointer:{location}"]
    got = backend.get(hits[0]["target"])
    assert got["content"] == f"Doc -> {location}"


def test_legacy_duplicate_fact_targets_deliver_resolvable_targets(backend):
    conn = sqlite3.connect(str(backend.db_path))
    try:
        for content in ("legacy one", "legacy two"):
            cur = conn.execute(
                "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
                " VALUES(?,?,?,?,?,?,?,0,?)",
                (
                    utc_now_iso(), "explicit", content, "legacy:dup", "write", "S1",
                    hashlib.sha256(content.encode("utf-8")).hexdigest(), "{}",
                ),
            )
            conn.execute(
                "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, content)
            )
        reserved = "legacy reserved fact"
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", reserved, "pointer:not-a-pointer", "write", "S1",
                hashlib.sha256(reserved.encode("utf-8")).hexdigest(), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, reserved)
        )
        conn.commit()
    finally:
        conn.close()
    hits = backend.search("legacy", "fts", 8)
    legacy_hits = [h for h in hits if h["content"] in {"legacy one", "legacy two"}]
    assert len(legacy_hits) == 2
    assert len({h["target"] for h in legacy_hits}) == 2
    for hit in legacy_hits:
        assert backend.get(hit["target"])["content"] == hit["content"]
    reserved_hit = [h for h in hits if h["content"] == "legacy reserved fact"][0]
    assert reserved_hit["target"].startswith("base-db:")
    assert backend.get(reserved_hit["target"])["content"] == "legacy reserved fact"


# ── review fix regressions: read-your-write for tokenless content ─────────────


@pytest.mark.parametrize(
    "content",
    ["!!!", "…", "——", "***", "。！？", "🙂🙂", "日本語", "\u200b"],
)
def test_punctuation_and_unicode_content_is_read_your_write(backend, content):
    out = backend.write("explicit", content)
    assert out["status"] == "stored"
    hits = backend.search(content, "fts", 5)
    assert [h["content"] for h in hits] == [content]
    assert hits[0]["target"] == out["target"]
    assert backend.get(hits[0]["target"])["content"] == content


def test_tokenless_search_paginates_and_ranks(backend):
    backend.write("explicit", "!!!")
    backend.write("explicit", "!!! !!!")
    one = backend.search("!!!", "fts", 1)
    assert len(one) == 1 and one[0]["rank"] == 1
    two = backend.search("!!!", "fts", 2)
    assert len(two) == 2
    assert [h["rank"] for h in two] == [1, 2]
    assert [h["content"] for h in two] == ["!!!", "!!! !!!"]


def test_tokenless_pointer_search_works(backend):
    backend.write_pointer("!!!", "!!!/loc.md")
    hits = backend.search("!!!", "pointers", 8)
    assert len(hits) == 1
    assert hits[0]["content"] == "!!! -> !!!/loc.md"
    assert backend.get(hits[0]["target"])["content"] == "!!! -> !!!/loc.md"


def test_punctuation_query_still_empty_without_matching_content(backend):
    backend.write("explicit", "alpha fact")
    backend.write_pointer("Alpha", "~/wiki/alpha.md")
    assert backend.search("!!!", "fts", 8) == []
    assert backend.search("!!!", "pointers", 8) == []


# ── review fix regressions: search input validation ───────────────────────────


@pytest.mark.parametrize("mode", ["fts", "pointers"])
@pytest.mark.parametrize("bad_k", [0, -1, -5, True, False, 1.5, "3", None])
def test_search_rejects_invalid_k(backend, mode, bad_k):
    backend.write("explicit", "alpha fact")
    backend.write_pointer("Alpha", "~/wiki/alpha.md")
    with pytest.raises(ValueError):
        backend.search("alpha", mode, bad_k)


def test_search_rejects_non_string_query(backend):
    for mode in ("fts", "pointers"):
        with pytest.raises(ValueError):
            backend.search(123, mode, 5)


def test_search_accepts_positive_k(backend):
    backend.write("explicit", "alpha fact")
    backend.write_pointer("Alpha", "~/wiki/alpha.md")
    assert len(backend.search("alpha", "fts", 1)) == 1
    assert len(backend.search("alpha", "pointers", 1)) == 1


# ── review fix regressions: scope containment / atomic lifecycle ──────────────


def _assert_unpublished(b):
    assert b._db is None
    assert b.db_path is None


def test_initialize_rejects_symlinked_store_dir_escape(tmp_path):
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / "plugin-data").mkdir(parents=True)
    outside.mkdir()
    outside.chmod(0o755)
    marker = outside / "keep.txt"
    marker.write_text("keep", encoding="utf-8")
    (home / "plugin-data" / "memrack").symlink_to(outside, target_is_directory=True)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert (outside.stat().st_mode & 0o777) == 0o755
    assert marker.read_text(encoding="utf-8") == "keep"
    assert not (outside / "memrack.db").exists()


def test_initialize_rejects_dangling_store_dir_symlink(tmp_path):
    home = tmp_path / "home"
    outside_target = tmp_path / "outside-missing"
    (home / "plugin-data").mkdir(parents=True)
    (home / "plugin-data" / "memrack").symlink_to(outside_target, target_is_directory=True)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert not outside_target.exists()


def test_initialize_rejects_symlinked_plugin_data(tmp_path):
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    (home / "plugin-data").symlink_to(outside, target_is_directory=True)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert not (outside / "memrack").exists()


def test_initialize_rejects_symlinked_db_file_escape(tmp_path):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    outside_file = tmp_path / "external.db"
    outside_file.write_bytes(b"external keep")
    outside_file.chmod(0o644)
    (store / "memrack.db").symlink_to(outside_file)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert outside_file.read_bytes() == b"external keep"
    assert (outside_file.stat().st_mode & 0o777) == 0o644


def test_initialize_rejects_dangling_db_symlink(tmp_path):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    outside_file = tmp_path / "missing-external.db"
    (store / "memrack.db").symlink_to(outside_file)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert not outside_file.exists()


def test_initialize_rejects_symlinked_wal_sibling(tmp_path):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    outside_file = tmp_path / "external-wal"
    outside_file.write_bytes(b"external wal")
    (store / "memrack.db-wal").symlink_to(outside_file)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert outside_file.read_bytes() == b"external wal"
    assert not (store / "memrack.db").exists()


def test_concurrent_initialize_publishes_scope_atomically(tmp_path, monkeypatch):
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    home_a.mkdir()
    home_b.mkdir()
    b = BaseDbBackend()
    seen = {str(home_a.resolve()): threading.Event(), str(home_b.resolve()): threading.Event()}
    real_scope_paths = base_db_module.scope_paths

    def _spy_scope_paths(home):
        paths = real_scope_paths(home)
        ev = seen.get(str(paths.home))
        if ev is not None:
            ev.set()
        return paths

    monkeypatch.setattr(base_db_module, "scope_paths", _spy_scope_paths)
    errors = []

    def _init(home):
        try:
            b.initialize(session_id="S", hermes_home=str(home))
        except BaseException as exc:  # pragma: no cover - asserted below
            errors.append(exc)

    t_a = threading.Thread(target=_init, args=(home_a,))
    t_b = threading.Thread(target=_init, args=(home_b,))
    with b._lock:
        t_a.start()
        t_b.start()
        assert seen[str(home_a.resolve())].wait(5.0)
        assert seen[str(home_b.resolve())].wait(5.0)
        # no scope dirs and no connection may be published while the lock is held
        assert not (home_a / "plugin-data" / "memrack").exists()
        assert not (home_b / "plugin-data" / "memrack").exists()
        assert b._path is None
        assert b._db is None
    t_a.join(5.0)
    t_b.join(5.0)
    assert not errors, errors
    assert b.db_path in {
        scope_paths(home_a).memrack_db, scope_paths(home_b).memrack_db
    }
    db_file = b._db.execute("PRAGMA database_list").fetchone()[2]
    assert db_file and Path(db_file).resolve() == b.db_path.resolve()
    try:
        out = b.write("explicit", "scope atomic fact")
        assert out["status"] == "stored"
        assert _raw_contents(b.db_path) == ["scope atomic fact"]
    finally:
        b.shutdown()


def test_failed_initialize_on_corrupt_db_publishes_no_connection(tmp_path):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    (store / "memrack.db").write_bytes(b"this is not a sqlite database")
    b = BaseDbBackend()
    with pytest.raises(sqlite3.DatabaseError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    for call in (
        lambda: b.write("explicit", "x"),
        lambda: b.search("x", "fts", 5),
        lambda: b.touch([1]),
        lambda: b.write_pointer("S", "loc"),
    ):
        with pytest.raises(RuntimeError):
            call()


def test_failed_reinitialize_keeps_previous_working_scope(tmp_path):
    good_home = tmp_path / "good-home"
    bad_home = tmp_path / "bad-home"
    bad_store = bad_home / "plugin-data" / "memrack"
    bad_store.mkdir(parents=True)
    (bad_store / "memrack.db").write_bytes(b"corrupt bytes")
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(good_home))
    try:
        good_target = b.write("explicit", "good scope fact")["target"]
        with pytest.raises(sqlite3.DatabaseError):
            b.initialize(session_id="S2", hermes_home=str(bad_home))
        assert b.db_path == scope_paths(good_home).memrack_db
        assert b.get(good_target)["content"] == "good scope fact"
        assert b._db.in_transaction is False
    finally:
        b.shutdown()


def test_reinitialize_switches_scope_atomically(tmp_path):
    home_a = tmp_path / "home-a"
    home_b = tmp_path / "home-b"
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(home_a))
    try:
        b.write("explicit", "fact in a")
        b.initialize(session_id="S2", hermes_home=str(home_b))
        assert b.db_path == scope_paths(home_b).memrack_db
        assert b.search("fact", "fts", 8) == []
        b.write("explicit", "fact in b")
        assert [h["content"] for h in b.search("fact", "fts", 8)] == ["fact in b"]
    finally:
        b.shutdown()
    check_a = BaseDbBackend()
    check_a.initialize(session_id="S3", hermes_home=str(home_a))
    try:
        assert [h["content"] for h in check_a.search("fact", "fts", 8)] == ["fact in a"]
    finally:
        check_a.shutdown()


def _race_setup(backend, op_name):
    if op_name in ("get", "search", "touch"):
        return backend.write("explicit", "race target fact")
    if op_name == "on_memory_write_remove":
        backend.on_memory_write("add", "memory", "race remove entry", session_id="S1")
        return None
    if op_name == "on_memory_write_patch":
        backend.on_memory_write("add", "memory", "race old entry", session_id="S1")
        return None
    return None


def _race_op(backend, op_name):
    if op_name == "write":
        return lambda: backend.write("explicit", "race written fact")
    if op_name == "get":
        return lambda: backend.get("base-db:1")
    if op_name == "search":
        return lambda: backend.search("race", "fts", 5)
    if op_name == "touch":
        return lambda: backend.touch([1])
    if op_name == "write_pointer":
        return lambda: backend.write_pointer("Race", "~/wiki/race.md")
    if op_name == "on_memory_write_add":
        return lambda: backend.on_memory_write("add", "memory", "race added fact", session_id="S1")
    if op_name == "on_memory_write_remove":
        return lambda: backend.on_memory_write(
            "remove", "memory", "race remove entry", session_id="S1"
        )
    if op_name == "on_memory_write_patch":
        return lambda: backend.on_memory_write(
            "patch", "memory", "race new entry",
            metadata={"previous_content": "race old entry"}, session_id="S1",
        )
    raise AssertionError(op_name)


@pytest.mark.parametrize(
    "op_name",
    [
        "write", "get", "search", "touch", "write_pointer",
        "on_memory_write_add", "on_memory_write_remove", "on_memory_write_patch",
    ],
)
def test_shutdown_waits_for_inflight_operation(tmp_path, monkeypatch, op_name):
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(tmp_path))
    _race_setup(b, op_name)
    entered = threading.Event()
    release = threading.Event()
    orig = b._connection

    def _slow_connection():
        entered.set()
        assert release.wait(5.0)
        return orig()

    monkeypatch.setattr(b, "_connection", _slow_connection)
    box = {}

    def _run():
        try:
            box["value"] = _race_op(b, op_name)()
        except BaseException as exc:
            box["error"] = exc

    worker = threading.Thread(target=_run)
    worker.start()
    assert entered.wait(5.0)
    shutdown_done = threading.Event()

    def _shutdown():
        b.shutdown()
        shutdown_done.set()

    closer = threading.Thread(target=_shutdown)
    closer.start()
    try:
        assert not shutdown_done.wait(0.1)
    finally:
        release.set()
        worker.join(5.0)
        closer.join(5.0)
    assert shutdown_done.is_set()
    assert "error" not in box, box.get("error")
    assert b._db is None
    with pytest.raises(RuntimeError):
        b.write("explicit", "after shutdown")


# ── review r2 regressions: COMMIT failure rollback ────────────────────────────


def _deny_commit_authorizer(conn):
    def _auth(action, arg1, _arg2, _dbname, _source):
        if action == sqlite3.SQLITE_TRANSACTION and arg1 == "COMMIT":
            return sqlite3.SQLITE_DENY
        return sqlite3.SQLITE_OK

    conn.set_authorizer(_auth)
    return _auth


def test_commit_failure_rolls_back_and_preserves_exception(backend):
    healthy = backend.write("explicit", "already healthy fact")
    assert healthy["status"] == "stored"
    _deny_commit_authorizer(backend._db)
    with pytest.raises(sqlite3.DatabaseError):
        backend.write("explicit", "rejected at commit", target_hint="custom:rejected")
    assert backend._db.in_transaction is False
    assert backend.get("custom:rejected") is None
    assert backend.search("rejected at commit", "fts", 8) == []
    assert backend.search("healthy", "fts", 8)[0]["content"] == "already healthy fact"
    # the connection is usable again (authorizer cleared, no dangling transaction)
    backend._db.set_authorizer(None)
    after = backend.write("explicit", "after commit failure")
    assert after["status"] == "stored"
    assert backend.get(after["target"])["content"] == "after commit failure"
    assert _raw_contents(backend.db_path) == [
        "already healthy fact",
        "after commit failure",
    ]


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_commit_failure_rolls_back_previous_and_new(backend, action):
    backend.on_memory_write("add", "memory", "old durable text", session_id="S1")
    _deny_commit_authorizer(backend._db)
    with pytest.raises(sqlite3.DatabaseError):
        backend.on_memory_write(
            action, "memory", "new durable text",
            metadata={"previous_content": "old durable text"}, session_id="S1",
        )
    backend._db.set_authorizer(None)
    assert backend._db.in_transaction is False
    assert _raw_contents(backend.db_path) == ["old durable text"]
    assert [h["content"] for h in backend.search("durable", "fts", 8)] == [
        "old durable text"
    ]


def test_real_busy_at_commit_rolls_back_and_recovers(tmp_path):
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(tmp_path))
    reader = None
    try:
        b._db.execute("PRAGMA journal_mode=DELETE")
        b._db.execute("PRAGMA busy_timeout=50")
        reader = sqlite3.connect(str(b.db_path), isolation_level=None)
        reader.execute("BEGIN")
        reader.execute("SELECT content FROM facts").fetchall()  # SHARED lock
        with pytest.raises(sqlite3.OperationalError):
            b.write("explicit", "blocked at commit")
        assert b._db.in_transaction is False
        reader.execute("COMMIT")
        reader.close()
        reader = None
        assert b.search("blocked at commit", "fts", 8) == []
        assert b.write("explicit", "recovered write")["status"] == "stored"
        assert _raw_contents(b.db_path) == ["recovered write"]
    finally:
        if reader is not None:
            reader.close()
        b.shutdown()


# ── review r2 regressions: mirror remove ownership ────────────────────────────


def test_mirror_remove_never_deletes_explicit_fact_with_chosen_hint(backend):
    needle = "mirror text that never existed"
    hint = "builtin:memory#" + hashlib.sha256(needle.encode("utf-8")).hexdigest()[:8]
    x = backend.write("explicit", "unrelated explicit fact", target_hint=hint)
    assert x["status"] == "stored"
    assert x["target"] == hint
    out = backend.on_memory_write("remove", "memory", needle, session_id="S1")
    assert out["status"] == "not_found"
    assert out["removed"] == 0
    assert backend.get(hint)["content"] == "unrelated explicit fact"
    assert [h["content"] for h in backend.search("unrelated explicit", "fts", 8)] == [
        "unrelated explicit fact"
    ]


def test_mirror_remove_substring_never_deletes_explicit_fact_with_chosen_hint(backend):
    needle = "needle text missing from mirror"
    hint = "builtin:memory#" + hashlib.sha256(needle.encode("utf-8")).hexdigest()[:8]
    x = backend.write(
        "explicit", f"explicit holder of {needle} inside", target_hint=hint
    )
    assert x["target"] == hint
    out = backend.on_memory_write("remove", "memory", needle, session_id="S1")
    assert out["status"] == "not_found"
    assert out["removed"] == 0
    assert backend.get(hint)["content"] == f"explicit holder of {needle} inside"


def test_mirror_remove_never_deletes_legacy_collision_row(backend):
    needle = "legacy mirror target collision"
    fake_target = "builtin:memory#" + hashlib.sha256(needle.encode("utf-8")).hexdigest()[:8]
    content = "unrelated legacy explicit content"
    conn = sqlite3.connect(str(backend.db_path))
    try:
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", content, fake_target, "write", "S1",
                hashlib.sha256(content.encode("utf-8")).hexdigest(), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, content)
        )
        conn.commit()
    finally:
        conn.close()
    out = backend.on_memory_write("remove", "memory", needle, session_id="S1")
    assert out["status"] == "not_found"
    assert _raw_contents(backend.db_path) == [content]
    assert backend.get(fake_target)["content"] == content


# ── review r2 regressions: global dedupe keeps every owner ────────────────────


def test_mirror_duplicate_tracks_both_source_owners(backend):
    first = backend.on_memory_write("add", "profile", "shared owner content", session_id="S1")
    second = backend.on_memory_write("add", "memory", "shared owner content", session_id="S1")
    assert first["status"] == "stored"
    assert second["status"] == "duplicate"
    assert second["target"] == first["target"]
    removed_profile = backend.on_memory_write(
        "remove", "profile", "shared owner content", session_id="S1"
    )
    assert removed_profile["status"] == "removed"
    assert removed_profile["removed"] == 1
    assert [h["content"] for h in backend.search("shared owner", "fts", 8)] == [
        "shared owner content"
    ]
    assert _raw_contents(backend.db_path) == ["shared owner content"]
    removed_memory = backend.on_memory_write(
        "remove", "memory", "shared owner content", session_id="S1"
    )
    assert removed_memory["status"] == "removed"
    assert _raw_contents(backend.db_path) == []
    assert backend.search("shared owner", "fts", 8) == []


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_to_text_owned_elsewhere_keeps_replacement(backend, action):
    backend.on_memory_write("add", "memory", "the user drinks tea", session_id="S1")
    backend.on_memory_write("add", "profile", "the user drinks coffee", session_id="S1")
    out = backend.on_memory_write(
        action, "memory", "the user drinks coffee",
        metadata={"previous_content": "the user drinks tea"}, session_id="S1",
    )
    assert out["status"] == "duplicate"
    removed_profile = backend.on_memory_write(
        "remove", "profile", "the user drinks coffee", session_id="S1"
    )
    assert removed_profile["status"] == "removed" and removed_profile["removed"] == 1
    hits = backend.search("drinks coffee", "fts", 8)
    assert [h["content"] for h in hits] == ["the user drinks coffee"]
    assert backend.get(hits[0]["target"])["content"] == "the user drinks coffee"
    removed_memory = backend.on_memory_write(
        "remove", "memory", "the user drinks coffee", session_id="S1"
    )
    assert removed_memory["status"] == "removed"
    assert _raw_contents(backend.db_path) == []


def test_mirror_duplicate_of_explicit_fact_keeps_explicit_owner(backend):
    explicit = backend.write("explicit", "shared explicit mirror text")
    dup = backend.on_memory_write(
        "add", "memory", "shared explicit mirror text", session_id="S1"
    )
    assert dup["status"] == "duplicate"
    assert dup["target"] == explicit["target"]
    out = backend.on_memory_write(
        "remove", "memory", "shared explicit mirror text", session_id="S1"
    )
    assert out["status"] == "removed" and out["removed"] == 1
    assert backend.get(explicit["target"])["content"] == "shared explicit mirror text"
    assert _raw_contents(backend.db_path) == ["shared explicit mirror text"]


def test_legacy_owner_migration_is_idempotent(tmp_path):
    home = str(tmp_path)
    first = BaseDbBackend()
    first.initialize(session_id="S1", hermes_home=home)
    content = "legacy migrated mirror entry"
    target = "builtin:memory#" + hashlib.sha256(content.encode("utf-8")).hexdigest()[:8]
    conn = sqlite3.connect(str(first.db_path))
    try:
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", content, target, "write", "S1",
                hashlib.sha256(content.encode("utf-8")).hexdigest(), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, content)
        )
        conn.commit()
    finally:
        conn.close()
    first.shutdown()

    for _ in range(2):
        check = BaseDbBackend()
        check.initialize(session_id="S2", hermes_home=home)
        try:
            assert check._db.execute(
                "SELECT owner FROM fact_owners ORDER BY owner"
            ).fetchall() == [("builtin:memory",)]
        finally:
            check.shutdown()

    reopened = BaseDbBackend()
    reopened.initialize(session_id="S2", hermes_home=home)
    try:
        out = reopened.on_memory_write("remove", "memory", content, session_id="S2")
        assert out["status"] == "removed" and out["removed"] == 1
        assert _raw_contents(reopened.db_path) == []
    finally:
        reopened.shutdown()


# ── review r2 regressions: exact source identity ──────────────────────────────


def test_mirror_remove_respects_exact_source_with_hash_delimiter(backend):
    archive = backend.on_memory_write(
        "add", "memory#archive", "archive only text", session_id="S1"
    )
    assert archive["status"] == "stored"
    out = backend.on_memory_write("remove", "memory", "archive only text", session_id="S1")
    assert out["status"] == "not_found"
    assert out["removed"] == 0
    assert _raw_contents(backend.db_path) == ["archive only text"]
    assert [h["content"] for h in backend.search("archive only", "fts", 8)] == [
        "archive only text"
    ]


def test_mirror_remove_archive_does_not_touch_plain_memory(backend):
    plain = backend.on_memory_write("add", "memory", "plain memory text", session_id="S1")
    archive = backend.on_memory_write(
        "add", "memory#archive", "archive mirror text", session_id="S1"
    )
    assert plain["status"] == "stored" and archive["status"] == "stored"
    out = backend.on_memory_write(
        "remove", "memory#archive", "archive mirror text", session_id="S1"
    )
    assert out["status"] == "removed" and out["removed"] == 1
    assert _raw_contents(backend.db_path) == ["plain memory text"]


# ── review r2 regressions: stable pointer targets ─────────────────────────────


def test_pointer_targets_stay_stable_after_future_inserts(backend):
    backend.write_pointer("first", "loc")
    backend.write_pointer("second", "loc")
    first_hit = backend.search("first", "pointers", 10)[0]
    special_target = first_hit["target"]
    second_target = backend.search("second", "pointers", 10)[0]["target"]
    assert special_target != second_target
    backend.write_pointer("third", "loc#1")
    third_hit = backend.search("third", "pointers", 10)[0]
    assert third_hit["target"] != special_target
    assert backend.get(special_target)["content"] == "first -> loc"
    assert backend.get(second_target)["content"] == "second -> loc"
    assert backend.get(third_hit["target"])["content"] == "third -> loc#1"
    # legacy target emitted by the previous target scheme still resolves to first
    legacy = backend.get("pointer:loc#1")
    assert legacy is not None and legacy["content"] == "first -> loc"


def test_pointer_targets_survive_reopen_and_reserved_locations(tmp_path):
    home = str(tmp_path)
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=home)
    try:
        b.write_pointer("first", "loc")
        b.write_pointer("second", "loc")
        targets = {
            h["content"]: h["target"]
            for h in b.search("loc", "pointers", 10)
        }
    finally:
        b.shutdown()
    reopened = BaseDbBackend()
    reopened.initialize(session_id="S2", hermes_home=home)
    try:
        for content, target in targets.items():
            assert reopened.get(target)["content"] == content
        reopened.write_pointer("hash-loc", "loc#2")
        assert reopened.get(targets["first -> loc"])["content"] == "first -> loc"
        assert reopened.get(targets["second -> loc"])["content"] == "second -> loc"
    finally:
        reopened.shutdown()


def test_pointer_reserved_location_does_not_misroute_canonical_target(backend):
    backend.write_pointer("alpha", "loc")
    beta = backend.write_pointer("beta", "#1")
    assert beta is None  # write_pointer returns None by contract
    hits = {h["content"]: h["target"] for h in backend.search("beta", "pointers", 10)}
    beta_target = hits["beta -> #1"]
    assert beta_target != "pointer:#1"
    assert backend.get(beta_target)["content"] == "beta -> #1"
    assert backend.get("pointer:loc")["content"] == "alpha -> loc"


def test_legacy_pointer_disambiguated_target_resolves_by_id(backend):
    backend.write_pointer("first", "loc")
    backend.write_pointer("second", "loc")
    legacy = backend.get("pointer:loc#2")
    assert legacy is not None and legacy["content"] == "second -> loc"


# ── review r2 regressions: read-your-write with FTS syntax ────────────────────


def test_fts_syntax_content_is_read_your_write_even_with_other_matches(backend):
    first = backend.write("explicit", "content:alpha NOT beta")
    backend.write("explicit", "alpha")
    hits = backend.search("content:alpha NOT beta", "fts", 20)
    contents = [h["content"] for h in hits]
    assert contents[0] == "content:alpha NOT beta"
    assert "alpha" in contents
    assert backend.get(first["target"])["content"] == "content:alpha NOT beta"
    limited = backend.search("content:alpha NOT beta", "fts", 1)
    assert [h["content"] for h in limited] == ["content:alpha NOT beta"]


@pytest.mark.parametrize(
    "content, other",
    [
        ("alpha OR beta", "beta"),
        ("alpha AND beta", "alpha"),
        ('"quoted phrase"', "quoted phrase"),
        ("prefix*", "prefix word"),
        ("content:gamma", "gamma"),
        ("near(alpha beta, 2)", "alpha beta"),
        ("日本語 OR 中文", "日本語"),
        ("time 10:30 NOT beta", "10:30"),
    ],
)
def test_syntax_looking_fact_is_always_searchable_by_own_content(backend, content, other):
    out = backend.write("explicit", content)
    backend.write("explicit", other)
    hits = backend.search(content, "fts", 20)
    contents = [h["content"] for h in hits]
    assert content in contents
    assert contents[0] == content
    assert backend.get(out["target"])["content"] == content
    assert [h["content"] for h in backend.search(content, "fts", 1)] == [content]


# ── review r2 regressions: scope containment TOCTOU ───────────────────────────


def test_initialize_detects_store_dir_swap_before_connect(tmp_path, monkeypatch):
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    store = home / "plugin-data" / "memrack"
    backup = home / "plugin-data" / "memrack-swapped"
    real_connect = sqlite3.connect

    def _swapping_connect(*args, **kwargs):
        if store.is_dir() and not store.is_symlink() and not backup.exists():
            store.rename(backup)
            store.symlink_to(outside, target_is_directory=True)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(base_db_module.sqlite3, "connect", _swapping_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(outside.iterdir()) == []
    assert not (outside / "memrack.db").exists()


def test_initialize_rejects_store_dir_swapped_after_validation(tmp_path, monkeypatch):
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    (home / "plugin-data" / "memrack").mkdir(parents=True)
    outside.mkdir()
    real_assert = base_db_module.assert_scope_contained
    store = home / "plugin-data" / "memrack"
    backup = home / "plugin-data" / "memrack-swapped"

    def _swap_then_assert(paths):
        real_assert(paths)
        if store.is_dir() and not store.is_symlink() and not backup.exists():
            store.rename(backup)
            store.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(base_db_module, "assert_scope_contained", _swap_then_assert)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(outside.iterdir()) == []


# ── review r2 regressions: invalid input contract ─────────────────────────────


@pytest.mark.parametrize(
    "bad_tags", [3, "abc", [3], ["ok", 1], {"a": 1}, ("a",), True]
)
def test_write_rejects_invalid_tags(backend, bad_tags):
    with pytest.raises(ValueError):
        backend.write("explicit", "tag validation fact", tags=bad_tags)
    assert backend.search("tag validation", "fts", 8) == []


def test_search_rejects_none_query(backend):
    for mode in ("fts", "pointers"):
        with pytest.raises(ValueError):
            backend.search(None, mode, 5)


def test_huge_numeric_limits_raise_value_error(backend):
    with pytest.raises(ValueError):
        backend.search("alpha", "fts", 10**30)
    with pytest.raises(ValueError):
        backend.search("alpha", "pointers", 2**64)
    with pytest.raises(ValueError):
        backend.get("base-db:" + "9" * 40)
    with pytest.raises(ValueError):
        backend.get("pointer:#" + "9" * 40)
    assert backend.touch([10**40]) == 0
