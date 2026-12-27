"""tests/core/ltm/backends/test_base_db.py — contract tests for the base-db backend (L2)."""

import hashlib
import json
import logging
import os
import shutil
import sqlite3
import subprocess
import sys
import threading
import time
import types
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
        assert pointer_cols == [
            "id", "subject", "location", "kind", "ts", "checked", "target"
        ]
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


def test_write_rejects_legacy_curation_kind(backend):
    # the frozen contract restricts kind to {"explicit", "curated"}: the Flow
    # layer normalizes legacy "curation" — the backend never sees it.
    with pytest.raises(ValueError):
        backend.write("curation", "legacy kind fact")
    assert _fact_count(backend) == 0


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


def _fact_count(backend):
    return len(_raw_contents(backend.db_path))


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


def test_mirror_remove_legacy_entry_target_keeps_ambiguous_explicit_row(backend):
    # A legacy row with source='write' and an exact mirror-looking target is
    # ambiguous (mirror from the first writer generation vs explicit fact with
    # a chosen hint): conservative ownership keeps `write`, so a mirror remove
    # retracts only the mirror claim and never deletes the row.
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
    assert _raw_contents(backend.db_path) == [content]
    assert backend.get(target)["content"] == content
    owners = backend._db.execute("SELECT owner FROM fact_owners").fetchall()
    assert owners == [("write",)]
    again = backend.on_memory_write("remove", "memory", content, session_id="S1")
    assert again["status"] == "not_found" and again["removed"] == 0
    assert backend.get(target)["content"] == content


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
            ).fetchall() == [("builtin:memory",), ("write",)]
        finally:
            check.shutdown()

    reopened = BaseDbBackend()
    reopened.initialize(session_id="S2", hermes_home=home)
    try:
        # ambiguous legacy row: the mirror claim is retracted, the row survives
        out = reopened.on_memory_write("remove", "memory", content, session_id="S2")
        assert out["status"] == "removed" and out["removed"] == 1
        assert _raw_contents(reopened.db_path) == [content]
        assert reopened.get(target)["content"] == content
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
    # `pointer:loc#1` is a genuinely conflicting legacy alias (row id 1 at
    # `loc` vs the `loc#1` location): never silently the wrong row.
    assert backend.get("pointer:loc#1") is None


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


# ── review r3 regressions: predecessor-generated fixtures ─────────────────────

FIXTURE_DIR = Path(__file__).resolve().parent / "fixtures"

_LEGACY_CHOSEN = "legacy explicit chosen mirror hint"
_LEGACY_OTHER = "legacy explicit other hint"
_LEGACY_PLAIN = "legacy plain explicit entry"
_LEGACY_MIRROR = "legacy mirrored memory entry"
_LEGACY_ARCHIVE = "legacy archive mirror entry"


def _sha8(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:8]


def _content_hash(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def _install_fixture(tmp_path, name):
    """Copy a predecessor-generated store (real old-backend output) into a home."""
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    shutil.copyfile(FIXTURE_DIR / name, store / "memrack.db")
    return home


def _open_home(home):
    b = BaseDbBackend()
    b.initialize(session_id="UPGRADE", hermes_home=str(home))
    return b


def _owners(backend, fact_id):
    rows = backend._db.execute(
        "SELECT owner FROM fact_owners WHERE fact_id=? ORDER BY owner", (fact_id,)
    ).fetchall()
    return {r[0] for r in rows}


def _stored_row(db_path, content):
    conn = sqlite3.connect(str(db_path))
    try:
        return conn.execute(
            "SELECT id, content, target, source, hash FROM facts WHERE content=?",
            (content,),
        ).fetchone()
    finally:
        conn.close()


# ── review r3 regressions: legacy owner migration (conservative) ─────────────


def test_predecessor_explicit_mirror_hint_row_survives_upgrade_and_mirror_remove(
    tmp_path,
):
    home = _install_fixture(tmp_path, "predecessor_c0d518_facts.db")
    target = "builtin:memory#" + _sha8(_LEGACY_CHOSEN)
    b = _open_home(home)
    try:
        # conservative: explicit `write` owner AND the mirror claim
        assert _owners(b, 1) == {"write", "builtin:memory"}
        out = b.on_memory_write("remove", "memory", _LEGACY_CHOSEN, session_id="S2")
        assert out["removed"] == 1
        got = b.get(target)
        assert got is not None and got["content"] == _LEGACY_CHOSEN
        hits = b.search(_LEGACY_CHOSEN, "fts", 5)
        assert hits[0]["content"] == _LEGACY_CHOSEN
    finally:
        b.shutdown()

    reopened = _open_home(home)
    try:
        got = reopened.get(target)
        assert got is not None and got["content"] == _LEGACY_CHOSEN
        assert _owners(reopened, 1) == {"write"}
        again = reopened.on_memory_write(
            "remove", "memory", _LEGACY_CHOSEN, session_id="S3"
        )
        assert again["status"] == "not_found" and again["removed"] == 0
        assert reopened.get(target)["content"] == _LEGACY_CHOSEN
    finally:
        reopened.shutdown()


def test_predecessor_mirror_sourced_rows_keep_exact_mirror_owner(tmp_path):
    home = _install_fixture(tmp_path, "predecessor_c0d518_facts.db")
    b = _open_home(home)
    try:
        # Conservative: the old schema recorded only the first writer, so a
        # later explicit duplicate may be hidden under the mirror source. The
        # exact mirror owner is kept AND `write` keeps the row non-destructive.
        assert _owners(b, 4) == {"write", "builtin:memory"}
        assert _owners(b, 5) == {"write", "builtin:memory#archive"}
        assert _owners(b, 2) == {"write"}  # hint for a needle that is not the content
        assert _owners(b, 3) == {"write"}
        out = b.on_memory_write("remove", "memory", _LEGACY_MIRROR, session_id="S2")
        assert out["status"] == "removed" and out["removed"] == 1
        assert _owners(b, 4) == {"write"}
        assert _LEGACY_MIRROR in _raw_contents(b.db_path)
        wrong_source = b.on_memory_write(
            "remove", "memory", _LEGACY_ARCHIVE, session_id="S2"
        )
        assert wrong_source["status"] == "not_found"
        archive = b.on_memory_write(
            "remove", "memory#archive", _LEGACY_ARCHIVE, session_id="S2"
        )
        assert archive["status"] == "removed" and archive["removed"] == 1
        assert _owners(b, 5) == {"write"}
        assert _LEGACY_ARCHIVE in _raw_contents(b.db_path)
        # explicit rows (including the chosen-hint one) stay untouched
        assert sorted(_raw_contents(b.db_path)) == sorted(
            [
                _LEGACY_CHOSEN,
                _LEGACY_OTHER,
                _LEGACY_PLAIN,
                _LEGACY_MIRROR,
                _LEGACY_ARCHIVE,
            ]
        )
    finally:
        b.shutdown()


def test_predecessor_v1_mirror_rows_are_preserved_conservatively(tmp_path):
    home = _install_fixture(tmp_path, "predecessor_v1_facts.db")
    b = _open_home(home)
    try:
        # v1 wrote mirror entries through write(): source='write' + mirror target.
        # They are indistinguishable from explicit facts with a chosen hint.
        assert _owners(b, 1) == {"write", "builtin:memory"}
        assert _owners(b, 2) == {"write"}
        assert _owners(b, 3) == {"write", "builtin:memory"}
        out = b.on_memory_write(
            "remove", "memory", "v1 mirrored memory entry", session_id="S2"
        )
        assert out["status"] == "removed" and out["removed"] == 1
        assert "v1 mirrored memory entry" in _raw_contents(b.db_path)
        hits = b.search("v1 mirrored memory entry", "fts", 5)
        assert hits[0]["content"] == "v1 mirrored memory entry"
    finally:
        b.shutdown()
    reopened = _open_home(home)
    try:
        assert _owners(reopened, 1) == {"write"}
        hits = reopened.search("v1 mirrored memory entry", "fts", 5)
        assert hits[0]["content"] == "v1 mirrored memory entry"
    finally:
        reopened.shutdown()


def test_predecessor_migration_is_idempotent_and_conservative(tmp_path):
    home = _install_fixture(tmp_path, "predecessor_c0d518_facts.db")
    snapshots = []
    for _ in range(2):
        b = _open_home(home)
        try:
            snapshots.append(
                b._db.execute(
                    "SELECT fact_id, owner FROM fact_owners ORDER BY fact_id, owner"
                ).fetchall()
            )
            write_ids = [
                r[0]
                for r in b._db.execute(
                    "SELECT id FROM facts WHERE source='write'"
                ).fetchall()
            ]
            assert write_ids
            for fact_id in write_ids:
                assert "write" in _owners(b, fact_id)
        finally:
            b.shutdown()
    assert snapshots[0] == snapshots[1]
    assert snapshots[0] == [
        (1, "builtin:memory"),
        (1, "write"),
        (2, "write"),
        (3, "write"),
        (4, "builtin:memory"),
        (4, "write"),
        (5, "builtin:memory#archive"),
        (5, "write"),
    ]


# ── review r3 regressions: content identity + owner together ──────────────────


def test_mirror_remove_needle_never_drops_owner_of_unrelated_target_row(backend):
    needle = "never existed"
    hint = "builtin:memory#" + _sha8(needle)
    row = backend.write("explicit", "unrelated", target_hint=hint)
    assert row["target"] == hint
    dup = backend.on_memory_write("add", "memory", "unrelated", session_id="S1")
    assert dup["status"] == "duplicate" and dup["target"] == hint
    assert _owners(backend, row["id"]) == {"write", "builtin:memory"}
    out = backend.on_memory_write("remove", "memory", needle, session_id="S1")
    assert out["status"] == "not_found" and out["removed"] == 0
    assert _owners(backend, row["id"]) == {"write", "builtin:memory"}
    stored = _stored_row(backend.db_path, "unrelated")
    assert stored is not None
    assert stored[2] == hint and stored[4] == _content_hash("unrelated")
    got = backend.get(hint)
    assert got is not None and got["content"] == "unrelated"
    assert [h["content"] for h in backend.search("unrelated", "fts", 5)] == ["unrelated"]


def test_mirror_remove_needle_never_deletes_last_owner_unrelated_row(tmp_path):
    home = tmp_path / "home"
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(home))
    needle = "never existed"
    hint = "builtin:memory#" + _sha8(needle)
    content = "unrelated last-owner content"
    conn = sqlite3.connect(str(b.db_path))
    try:
        cur = conn.execute(
            "INSERT INTO facts(ts, kind, content, target, source, session_id, hash, hits, meta)"
            " VALUES(?,?,?,?,?,?,?,0,?)",
            (
                utc_now_iso(), "explicit", content, hint, "builtin:memory", "S1",
                _content_hash(content), "{}",
            ),
        )
        conn.execute(
            "INSERT INTO facts_fts(rowid, content) VALUES(?, ?)", (cur.lastrowid, content)
        )
        conn.commit()
    finally:
        conn.close()
    try:
        # ownerless row (no fact_owners entry): derived conservative owners
        out = b.on_memory_write("remove", "memory", needle, session_id="S1")
        assert out["status"] == "not_found" and out["removed"] == 0
        assert [h["content"] for h in b.search("unrelated last-owner", "fts", 5)] == [
            content
        ]
        # patch/replace driven by the same wrong needle does not delete it either
        for action in ("patch", "replace"):
            res = b.on_memory_write(
                action, "memory", f"replacement text {action}",
                metadata={"previous_content": needle}, session_id="S1",
            )
            assert res["status"] == "stored", res
        assert [h["content"] for h in b.search("unrelated last-owner", "fts", 5)] == [
            content
        ]
    finally:
        b.shutdown()

    reopened = BaseDbBackend()
    reopened.initialize(session_id="S2", hermes_home=str(home))
    try:
        assert _owners(reopened, 1) == {"builtin:memory", "write"}
        out = reopened.on_memory_write("remove", "memory", needle, session_id="S2")
        assert out["status"] == "not_found" and out["removed"] == 0
        assert [
            h["content"] for h in reopened.search("unrelated last-owner", "fts", 5)
        ] == [content]
    finally:
        reopened.shutdown()


@pytest.mark.parametrize("action", ["patch", "replace"])
def test_mirror_patch_with_missing_needle_keeps_explicit_hint_row_owners(backend, action):
    needle = "never existed"
    hint = "builtin:memory#" + _sha8(needle)
    row = backend.write("explicit", "unrelated explicit holder", target_hint=hint)
    backend.on_memory_write("add", "memory", "unrelated explicit holder", session_id="S1")
    assert _owners(backend, row["id"]) == {"write", "builtin:memory"}
    out = backend.on_memory_write(
        action, "memory", "new mirror entry text",
        metadata={"previous_content": needle}, session_id="S1",
    )
    assert out["status"] == "stored"
    assert _owners(backend, row["id"]) == {"write", "builtin:memory"}
    assert backend.get(hint)["content"] == "unrelated explicit holder"
    assert "new mirror entry text" in _raw_contents(backend.db_path)
    # the real content needle retracts only the mirror claim, row stays
    out2 = backend.on_memory_write(
        action, "memory", "second mirror entry text",
        metadata={"previous_content": "unrelated explicit holder"}, session_id="S1",
    )
    assert out2["status"] == "stored"
    assert _owners(backend, row["id"]) == {"write"}
    assert backend.get(hint)["content"] == "unrelated explicit holder"
    assert "second mirror entry text" in _raw_contents(backend.db_path)


# ── review r3 regressions: legacy pointer alias ambiguity ─────────────────────


def test_predecessor_pointer_aliases_never_misroute(tmp_path):
    home = _install_fixture(tmp_path, "predecessor_c0d518_pointers.db")
    b = _open_home(home)
    try:
        special = b.search("special", "pointers", 10)[0]
        assert special["target"] == "pointer:#2"
        assert b.get("pointer:#2")["content"] == "special -> loc#1"
        first = b.search("first", "pointers", 10)[0]
        assert first["target"] == "pointer:loc"
        assert b.get("pointer:loc")["content"] == "first -> loc"
        # Legacy c0d518 targets stay tied to their original rows:
        # `pointer:loc#1` was the exact location `loc#1`;
        assert b.get("pointer:loc#1")["content"] == "special -> loc#1"
        # `pointer:#1` was the legacy bare form of location `#1`.
        assert b.get("pointer:#1")["content"] == "alpha -> #1"
        # unambiguous legacy id-suffixed targets still resolve
        assert b.get("pointer:dup#4")["content"] == "dupA -> dup"
        assert b.get("pointer:dup#5")["content"] == "dupB -> dup"
        # every emitted pointer target resolves to exactly its own row
        for query in ("loc", "dup", "alpha", "doc"):
            hits = b.search(query, "pointers", 10)
            assert hits
            for hit in hits:
                got = b.get(hit["target"])
                assert got is not None and got["content"] == hit["content"]
    finally:
        b.shutdown()


def test_predecessor_pointer_store_aliases_after_future_inserts_and_reopen(tmp_path):
    home = _install_fixture(tmp_path, "predecessor_c0d518_pointers.db")
    b = _open_home(home)
    try:
        emitted = {
            h["target"]: h["content"]
            for q in ("loc", "dup", "alpha", "doc")
            for h in b.search(q, "pointers", 10)
        }
        b.write_pointer("later", "loc")
        b.write_pointer("clash", "dup#4")
        # legacy aliases stay pinned to their historical rows, never rerouted
        assert b.get("pointer:loc#1")["content"] == "special -> loc#1"
        assert b.get("pointer:dup#4")["content"] == "dupA -> dup"
        for target, content in emitted.items():
            assert b.get(target)["content"] == content
        later = b.search("later", "pointers", 10)[0]
        assert later["target"].startswith("pointer:")
        assert b.get(later["target"])["content"] == "later -> loc"
        clash = b.search("clash", "pointers", 10)[0]
        assert b.get(clash["target"])["content"] == "clash -> dup#4"
    finally:
        b.shutdown()
    reopened = _open_home(home)
    try:
        for target, content in emitted.items():
            assert reopened.get(target)["content"] == content
        assert reopened.get("pointer:loc#1")["content"] == "special -> loc#1"
        assert reopened.get("pointer:dup#4")["content"] == "dupA -> dup"
        assert reopened.get(later["target"])["content"] == "later -> loc"
        assert reopened.get(clash["target"])["content"] == "clash -> dup#4"
    finally:
        reopened.shutdown()


def test_canonical_pointer_target_wins_over_legacy_bare_location(backend):
    backend.write_pointer("canon", "loc#1")  # row 1 -> canonical pointer:#1
    backend.write_pointer("hashloc", "#1")  # row 2 -> canonical pointer:#2
    assert backend.search("canon", "pointers", 10)[0]["target"] == "pointer:#1"
    # the currently emitted canonical target always round-trips to its own row
    assert backend.get("pointer:#1")["content"] == "canon -> loc#1"
    assert backend.get("pointer:#2")["content"] == "hashloc -> #1"


def test_conflicting_pointer_alias_without_current_emitter_returns_none(backend):
    backend.write_pointer("plain", "loc")  # row 1 -> pointer:loc (bare form)
    backend.write_pointer("hashloc", "#1")  # row 2 -> canonical pointer:#2
    assert backend.get("pointer:loc")["content"] == "plain -> loc"
    assert backend.get("pointer:#2")["content"] == "hashloc -> #1"
    # `pointer:#1` could name row id 1 or the legacy bare location `#1`
    assert backend.get("pointer:#1") is None


# ── review r3 regressions: scope containment at every ancestor + window ───────


def test_initialize_rejects_ancestor_swap_after_validation_before_open(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    moved = tmp_path / "moved"
    real_assert = base_db_module.assert_scope_contained

    def _swap_then_assert(paths):
        real_assert(paths)
        if (home / "plugin-data").is_dir() and not (home / "plugin-data").is_symlink():
            (home / "plugin-data").rename(moved)
            (home / "plugin-data").symlink_to(moved, target_is_directory=True)

    monkeypatch.setattr(base_db_module, "assert_scope_contained", _swap_then_assert)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(moved.rglob("memrack.db*")) == []


def test_initialize_rejects_ancestor_swap_between_open_and_connect(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    moved = tmp_path / "moved"
    real_open = base_db_module.open_scope_dirs

    def _open_then_swap(paths):
        fd = real_open(paths)
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        return fd

    monkeypatch.setattr(base_db_module, "open_scope_dirs", _open_then_swap)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(moved.rglob("memrack.db*")) == []


def test_initialize_rejects_ancestor_swap_during_connect_without_residue(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    moved = tmp_path / "moved"
    real_connect = sqlite3.connect

    def _swap_connect(*args, **kwargs):
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(base_db_module.sqlite3, "connect", _swap_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert (home / "plugin-data").is_symlink()
    # fail closed: even the empty database file sqlite created is removed
    assert list(moved.rglob("memrack.db*")) == []
    with pytest.raises(RuntimeError):
        b.write("explicit", "never published")


def test_initialize_rejects_ancestor_swap_during_schema_before_publish(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    moved = tmp_path / "moved"
    b = BaseDbBackend()
    orig_migrate = b._migrate_fact_owners

    def _swap_then_migrate(conn):
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        orig_migrate(conn)

    monkeypatch.setattr(b, "_migrate_fact_owners", _swap_then_migrate)
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    # the freshly created store (schema + wal/shm) is discarded, not left behind
    assert list(moved.rglob("memrack.db*")) == []


def test_initialize_rejects_store_dir_swap_during_connect_without_residue(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    outside = tmp_path / "outside"
    home.mkdir()
    outside.mkdir()
    store = home / "plugin-data" / "memrack"
    backup = home / "plugin-data" / "saved"
    real_connect = sqlite3.connect

    def _swap_connect(*args, **kwargs):
        if store.is_dir() and not store.is_symlink() and not backup.exists():
            store.rename(backup)
            store.symlink_to(outside, target_is_directory=True)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(base_db_module.sqlite3, "connect", _swap_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S1", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(outside.iterdir()) == []
    # the database file sqlite created under the renamed store is cleaned up
    assert list(backup.rglob("memrack.db*")) == []


def test_ancestor_swap_during_connect_keeps_existing_store_data(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    seed = BaseDbBackend()
    seed.initialize(session_id="S1", hermes_home=str(home))
    try:
        seed.write("explicit", "existing fact before swap")
    finally:
        seed.shutdown()
    moved = tmp_path / "moved"
    real_connect = sqlite3.connect

    def _swap_connect(*args, **kwargs):
        if (home / "plugin-data").is_dir() and not (home / "plugin-data").is_symlink():
            (home / "plugin-data").rename(moved)
            (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        return real_connect(*args, **kwargs)

    monkeypatch.setattr(base_db_module.sqlite3, "connect", _swap_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S2", hermes_home=str(home))
    _assert_unpublished(b)
    existing = moved / "memrack" / "memrack.db"
    assert existing.is_file()
    assert _raw_contents(existing) == ["existing fact before swap"]


def test_swapped_ancestor_after_publish_never_redirects_writes(tmp_path):
    home = tmp_path / "home"
    home.mkdir()
    b = BaseDbBackend()
    b.initialize(session_id="S1", hermes_home=str(home))
    moved = tmp_path / "moved"
    fresh = tmp_path / "fresh"
    fresh.mkdir()
    (home / "plugin-data").rename(moved)
    (home / "plugin-data").symlink_to(fresh, target_is_directory=True)
    try:
        out = b.write("explicit", "after publish fact")
        assert out["status"] == "stored"
        # the live connection keeps its validated inode: the symlinked target
        # never receives a single byte
        assert list(fresh.iterdir()) == []
        assert list(moved.rglob("memrack.db"))
    finally:
        b.shutdown()
    # a fresh initialize through the swapped chain fails closed
    other = BaseDbBackend()
    with pytest.raises(PathLawError):
        other.initialize(session_id="S2", hermes_home=str(home))
    _assert_unpublished(other)


# ── review r3 regressions: literal read-your-write when MATCH fails ───────────


@pytest.mark.parametrize(
    "content",
    [
        "content:\x00",
        'content:"\x00',
        "content:alpha\x00beta",
        "\x00",
        "content:(\x00",
        '"\x00',
        "NEAR(\x00",
    ],
)
def test_literal_nul_content_is_read_your_write(backend, content):
    out = backend.write("explicit", content)
    assert out["status"] == "stored"
    assert [h["content"] for h in backend.search(content, "fts", 1)] == [content]
    hits = backend.search(content, "fts", 5)
    assert hits and hits[0]["content"] == content
    assert hits[0]["target"] == out["target"]
    assert backend.get(out["target"])["content"] == content


def test_literal_nul_ryw_ranks_exact_match_first(backend):
    target_content = "content:\x00"
    out = backend.write("explicit", target_content)
    backend.write("explicit", "content:\x00 plus competitor")
    hits = backend.search(target_content, "fts", 1)
    assert [h["content"] for h in hits] == [target_content]
    assert hits[0]["target"] == out["target"]


@pytest.mark.parametrize(
    "content",
    [
        "content:(",
        'content:"',
        "content:^",
        "NEAR(",
        "content:OR",
        'content:"unterminated',
        "content:-",
        "alpha:",
    ],
)
def test_malformed_fts_syntax_content_is_read_your_write(backend, content):
    out = backend.write("explicit", content)
    assert out["status"] == "stored"
    assert [h["content"] for h in backend.search(content, "fts", 1)] == [content]
    assert [h["content"] for h in backend.search(content, "fts", 5)][0] == content


# ── review r3 regressions: frozen write contract validation ───────────────────


@pytest.mark.parametrize(
    "kind",
    ["curation", "note", "", None, 7, ["explicit"], {"k": "x"}, True, b"explicit"],
)
def test_write_rejects_every_kind_outside_contract(backend, kind):
    with pytest.raises(ValueError):
        backend.write(kind, "valid content")
    assert _fact_count(backend) == 0


@pytest.mark.parametrize(
    "hint", [123, 1.5, ["x"], {"a": 1}, ("x",), b"x", True]
)
def test_write_rejects_non_string_target_hint(backend, hint):
    with pytest.raises(ValueError):
        backend.write("explicit", "hint validation fact", target_hint=hint)
    assert _fact_count(backend) == 0


@pytest.mark.parametrize("bad_session", [["x"], {"s": 1}, 7, b"x", 1.5, True])
def test_write_rejects_non_string_session_id(backend, bad_session):
    with pytest.raises(ValueError):
        backend.write("explicit", "session validation fact", session_id=bad_session)
    assert _fact_count(backend) == 0


@pytest.mark.parametrize("mode", ["fts", "pointers"])
@pytest.mark.parametrize("bad_session", [["x"], {"s": 1}, 7, b"x"])
def test_search_rejects_non_string_session_id(backend, mode, bad_session):
    backend.write("explicit", "alpha fact")
    backend.write_pointer("Alpha", "~/wiki/alpha.md")
    with pytest.raises(ValueError):
        backend.search("alpha", mode, 5, session_id=bad_session)


def test_write_rejects_surrogate_content_without_side_effects(backend):
    with pytest.raises(ValueError):
        backend.write("explicit", "\ud800")
    assert _fact_count(backend) == 0


def test_write_rejects_surrogate_session_and_hint(backend):
    with pytest.raises(ValueError):
        backend.write("explicit", "unicode session fact", session_id="\ud800")
    with pytest.raises(ValueError):
        backend.write("explicit", "unicode hint fact", target_hint="\ud800")
    assert _fact_count(backend) == 0


def test_write_accepts_unicode_content_and_session(backend):
    out = backend.write("explicit", "Grüße 🙂 日本語", session_id="séance-🙂")
    assert out["status"] == "stored"
    got = backend.get(out["target"])
    assert got["content"] == "Grüße 🙂 日本語"


def test_write_accepts_none_and_blank_target_hint(backend):
    a = backend.write("explicit", "hint none fact", target_hint=None)
    assert a["target"] == f"base-db:{a['id']}"
    b = backend.write("explicit", "hint blank fact", target_hint="  ")
    assert b["target"] == f"base-db:{b['id']}"


def test_mirror_rejects_invalid_arguments_without_side_effects(backend):
    with pytest.raises(ValueError):
        backend.on_memory_write(
            "add", "memory", "mirror invalid session", session_id=["x"]
        )
    with pytest.raises(ValueError):
        backend.on_memory_write(
            "remove", "memory", "mirror invalid session remove", session_id=["x"]
        )
    with pytest.raises(ValueError):
        backend.on_memory_write("add", ["memory"], "mirror invalid target", session_id="S1")
    with pytest.raises(ValueError):
        backend.on_memory_write(
            "patch", "memory", "x", metadata=["prev"], session_id="S1"
        )
    with pytest.raises(ValueError):
        backend.on_memory_write(
            "patch", "memory", "x", metadata={"previous_content": ["prev"]},
            session_id="S1",
        )
    with pytest.raises(ValueError):
        backend.on_memory_write("add", "memory", "\ud800", session_id="S1")
    assert _fact_count(backend) == 0


def test_touch_rejects_non_iterable_ids(backend):
    for bad in (None, 5, "7", b"1"):
        with pytest.raises(ValueError):
            backend.touch(bad)


# ── review r4 regressions: genuine predecessor writers + data loss ────────────

_REPO_ROOT = Path(__file__).resolve().parents[4]
_PREDECESSORS = {
    "c0d518258f": "8bd225a8c42d24da368ef5142d1004e9c21a398992f8fdc5bdaacdb65b0bad9c",
    "7afd169110": "1367e80965f8ff5910cdbc7ddbfb9b35271876c2fce92e39bd40a708823d460b",
    "29ebef0b99": "d76e61c036984569d6682cc5195a4ed0bb06d19cf16c39bfbd250fd72b2c7c2b",
}


def _load_predecessor(commit):
    source = subprocess.check_output(
        ["git", "show", f"{commit}:memrack_core/ltm/backends/base_db.py"],
        cwd=_REPO_ROOT,
        text=True,
    )
    assert hashlib.sha256(source.encode("utf-8")).hexdigest() == _PREDECESSORS[commit]
    module = types.ModuleType(f"memrack_core.ltm.backends._pre_{commit}")
    module.__package__ = "memrack_core.ltm.backends"
    exec(compile(source, f"<{commit} base_db.py>", "exec"), module.__dict__)
    return module.BaseDbBackend


def _open_new(home):
    b = BaseDbBackend()
    b.initialize(session_id="UPGRADE2", hermes_home=str(home))
    return b


def test_predecessor_c0d518_mirror_then_explicit_duplicate_is_never_deleted(tmp_path):
    old = _load_predecessor("c0d518258f")
    home = tmp_path / "home"
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        mirrored = ob.on_memory_write(
            "add", "memory", "cobalt duplicate explicitly claimed", session_id="OLD"
        )
        explicit = ob.write(
            "explicit", "cobalt duplicate explicitly claimed", session_id="OLD"
        )
        assert mirrored["status"] == "stored"
        assert explicit["status"] == "duplicate"
        explicit_target = explicit["target"]
    finally:
        ob.shutdown()
    b = _open_new(home)
    try:
        row_id = explicit["id"]
        assert _owners(b, row_id) == {"write", "builtin:memory"}
        out = b.on_memory_write(
            "remove", "memory", "cobalt duplicate explicitly claimed", session_id="NEW"
        )
        assert out["status"] == "removed" and out["removed"] == 1
        assert b.get(explicit_target)["content"] == "cobalt duplicate explicitly claimed"
        assert _owners(b, row_id) == {"write"}
    finally:
        b.shutdown()
    reopened = _open_new(home)
    try:
        got = reopened.get(explicit_target)
        assert got is not None and got["content"] == "cobalt duplicate explicitly claimed"
        assert _owners(reopened, explicit["id"]) == {"write"}
        assert reopened.search("cobalt duplicate explicitly", "fts", 5)
    finally:
        reopened.shutdown()


def test_predecessor_c0d518_exact_whitespace_source_is_never_memory_owner(tmp_path):
    old = _load_predecessor("c0d518258f")
    home = tmp_path / "home"
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        spaced = ob.on_memory_write(
            "add", "memory ", "spaced source token", session_id="OLD"
        )
        plain = ob.on_memory_write(
            "add", "memory", "plain memory token", session_id="OLD"
        )
        assert spaced["status"] == "stored" and plain["status"] == "stored"
    finally:
        ob.shutdown()
    b = _open_new(home)
    try:
        assert _owners(b, spaced["id"]) == {"write", "builtin:memory "}
        assert "builtin:memory" not in _owners(b, spaced["id"])
        # distinct `memory` source must never delete the spaced-source fact
        wrong = b.on_memory_write(
            "remove", "memory", "spaced source token", session_id="NEW"
        )
        assert wrong["status"] == "not_found"
        assert b.get(spaced["target"])["content"] == "spaced source token"
        # removing the exact spaced source retracts only its mirror claim; the
        # historical row survives as conservatively write-owned
        exact = b.on_memory_write(
            "remove", "memory ", "spaced source token", session_id="NEW"
        )
        assert exact["status"] == "removed" and exact["removed"] == 1
        assert b.get(spaced["target"])["content"] == "spaced source token"
        assert _owners(b, spaced["id"]) == {"write"}
        assert b.get(plain["target"])["content"] == "plain memory token"
    finally:
        b.shutdown()


def test_predecessor_29ebef0b99_whitespace_mirror_is_preserved_nondestructively(
    tmp_path,
):
    old = _load_predecessor("29ebef0b99")
    home = tmp_path / "home"
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        raw = "  saffron mirrored whitespace  "
        out = ob.on_memory_write("add", "memory", raw, session_id="OLD")
        assert out["status"] == "stored"
        plain = ob.on_memory_write(
            "add", "memory", "v1 plain mirror token", session_id="OLD"
        )
        assert plain["status"] == "stored"
    finally:
        ob.shutdown()
    b = _open_new(home)
    try:
        # raw-input hash provenance cannot be reconstructed from stripped
        # stored content: no mirror claim is invented, but the row is kept.
        assert _owners(b, out["id"]) == {"write"}
        removed = b.on_memory_write(
            "remove", "memory", raw, session_id="NEW"
        )
        assert removed["status"] == "not_found"
        assert b.get(out["target"])["content"] == raw.strip()
        # whitespace-free v1 mirror target is recoverable and retracts only
        # the mirror claim, never deleting the row
        assert _owners(b, plain["id"]) == {"write", "builtin:memory"}
        retracted = b.on_memory_write(
            "remove", "memory", "v1 plain mirror token", session_id="NEW"
        )
        assert retracted["status"] == "removed" and retracted["removed"] == 1
        assert b.get(plain["target"])["content"] == "v1 plain mirror token"
        assert _owners(b, plain["id"]) == {"write"}
    finally:
        b.shutdown()


# ── review r4 regressions: concurrent initializer cleanup ownership ───────────

def test_concurrent_initializer_failure_never_unlinks_live_instance(tmp_path):
    home = tmp_path / "home"
    a = BaseDbBackend()
    b = BaseDbBackend()
    holder = {}

    def conflict(conn):
        b.initialize(session_id="B", hermes_home=str(home))
        holder["write"] = b.write("explicit", "committed by B instance")
        raise RuntimeError("injected failure in A")

    a._migrate_fact_owners = conflict
    with pytest.raises(RuntimeError, match="injected failure in A"):
        a.initialize(session_id="A", hermes_home=str(home))
    try:
        assert holder["write"]["status"] == "stored"
        db_path = home / "plugin-data" / "memrack" / "memrack.db"
        assert db_path.is_file()
        assert b.search("committed by B", "fts", 5)
    finally:
        b.shutdown()
    assert db_path.is_file()
    reopened = _open_new(home)
    try:
        hits = reopened.search("committed by B", "fts", 5)
        assert hits and hits[0]["content"] == "committed by B instance"
    finally:
        reopened.shutdown()


def test_concurrent_threads_failure_cleanup_is_ownership_safe(tmp_path):
    home = tmp_path / "home"
    ready = threading.Event()
    release = threading.Event()
    result = {}

    a = BaseDbBackend()

    def conflict(conn):
        ready.set()
        assert release.wait(5)
        raise RuntimeError("threaded failure in A")

    a._migrate_fact_owners = conflict

    def run_a():
        try:
            a.initialize(session_id="A", hermes_home=str(home))
        except BaseException as exc:
            result["error"] = exc

    thread = threading.Thread(target=run_a)
    thread.start()
    assert ready.wait(5)
    b = BaseDbBackend()
    b.initialize(session_id="B", hermes_home=str(home))
    try:
        b.write("explicit", "threaded B commit")
        release.set()
        thread.join(5)
        assert not thread.is_alive()
        assert isinstance(result.get("error"), RuntimeError)
        db_path = home / "plugin-data" / "memrack" / "memrack.db"
        assert db_path.is_file()
        assert b.search("threaded B", "fts", 5)
    finally:
        b.shutdown()
    assert db_path.is_file()
    reopened = _open_new(home)
    try:
        assert reopened.search("threaded B", "fts", 5)[0]["content"] == "threaded B commit"
    finally:
        reopened.shutdown()


def test_concurrent_process_initializer_failure_keeps_live_child_db(tmp_path):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    go = tmp_path / "go"
    child_script = tmp_path / "child_a.py"
    child_script.write_text(
        "import os, sys, time\n"
        "from pathlib import Path\n"
        "from memrack_core.ltm.backends.base_db import BaseDbBackend\n"
        "home, ready, go = sys.argv[1:4]\n"
        "a = BaseDbBackend()\n"
        "def conflict(conn):\n"
        "    Path(ready).write_text('1')\n"
        "    deadline = time.time() + 10\n"
        "    while not Path(go).exists() and time.time() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    raise RuntimeError('process failure in A')\n"
        "a._migrate_fact_owners = conflict\n"
        "try:\n"
        "    a.initialize(session_id='A', hermes_home=home)\n"
        "except RuntimeError as exc:\n"
        "    print('failed:', exc)\n"
        "else:\n"
        "    raise SystemExit('expected failure')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    child = subprocess.Popen(
        [sys.executable, str(child_script), str(home), str(ready), str(go)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10
        while not ready.exists() and time.time() < deadline:
            assert child.poll() is None
            time.sleep(0.02)
        assert ready.exists()
        b = _open_new(home)
        try:
            b.write("explicit", "cross-process B commit")
            go.write_text("1", encoding="utf-8")
            stdout, stderr = child.communicate(timeout=10)
            assert child.returncode == 0, (stdout, stderr)
            assert "process failure in A" in stdout
            db_path = home / "plugin-data" / "memrack" / "memrack.db"
            assert db_path.is_file()
            assert b.search("cross-process B", "fts", 5)
        finally:
            b.shutdown()
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
    assert db_path.is_file()
    reopened = _open_new(home)
    try:
        hits = reopened.search("cross-process B", "fts", 5)
        assert hits and hits[0]["content"] == "cross-process B commit"
    finally:
        reopened.shutdown()


# ── review r4 regressions: legacy pointer identity collision ──────────────────

def test_predecessor_c0d518_old_pointer_hash_target_never_reroutes_to_canonical(
    tmp_path,
):
    old = _load_predecessor("c0d518258f")
    home = tmp_path / "home"
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        ob.write_pointer("first", "alpha#1")
        ob.write_pointer("second", "#1")
        old_hit = ob.search("second", "pointers", 10)[0]
        old_target = old_hit["target"]
        old_get = ob.get(old_target)
        assert old_target == "pointer:#1"
        assert old_get["content"] == "second -> #1"
    finally:
        ob.shutdown()
    b = _open_new(home)
    try:
        # Old `pointer:#1` must never silently resolve to `first` (row id 1).
        got = b.get(old_target)
        assert got is None or got["content"] == "second -> #1"
        assert not (
            got is not None and got["content"].startswith("first ")
        )
        first = b.search("first", "pointers", 10)[0]
        second = b.search("second", "pointers", 10)[0]
        assert b.get(first["target"])["content"] == "first -> alpha#1"
        assert b.get(second["target"])["content"] == "second -> #1"
        assert first["target"] != second["target"]
        # later inserts must neither reroute nor break any delivered target
        b.write_pointer("third", "#1")
        b.write_pointer("fourth", "alpha#1")
        assert b.get(first["target"])["content"] == "first -> alpha#1"
        assert b.get(second["target"])["content"] == "second -> #1"
        for query in ("first", "second", "third", "fourth"):
            hit = b.search(query, "pointers", 10)[0]
            assert b.get(hit["target"])["content"] == hit["content"]
    finally:
        b.shutdown()
    reopened = _open_new(home)
    try:
        for target, content in (
            (first["target"], "first -> alpha#1"),
            (second["target"], "second -> #1"),
        ):
            assert reopened.get(target)["content"] == content
        for query in ("third", "fourth"):
            hit = reopened.search(query, "pointers", 10)[0]
            assert reopened.get(hit["target"])["content"] == hit["content"]
    finally:
        reopened.shutdown()


# ── review r4 regressions: final DB symlink / home / ancestor races ───────────

def _schema_tables(db_path):
    conn = sqlite3.connect(str(db_path))
    try:
        return sorted(
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
                " AND name NOT LIKE 'sqlite_%'"
            )
        )
    finally:
        conn.close()


@pytest.mark.parametrize("existing", [False, True])
@pytest.mark.parametrize("restore", [False, True])
def test_final_db_file_symlink_swap_before_connect_is_rejected(
    tmp_path, monkeypatch, existing, restore
):
    home = tmp_path / "home"
    store = home / "plugin-data" / "memrack"
    store.mkdir(parents=True)
    target = store / "memrack.db"
    outside = tmp_path / "outside.db"
    backup = tmp_path / "original.db"
    oc = sqlite3.connect(str(outside))
    try:
        oc.execute("CREATE TABLE outside_marker(x)")
        oc.commit()
    finally:
        oc.close()
    if existing:
        bc = BaseDbBackend()
        bc.initialize(session_id="SEED", hermes_home=str(home))
        bc.write("explicit", "existing inner fact", target_hint="custom:inner")
        bc.shutdown()
    real_connect = sqlite3.connect

    def swapping_connect(*args, **kwargs):
        if target.exists() or target.is_symlink():
            target.rename(backup)
        target.symlink_to(outside)
        conn = real_connect(*args, **kwargs)
        if restore:
            target.unlink()
            backup.rename(target)
        return conn

    monkeypatch.setattr(base_db_module.sqlite3, "connect", swapping_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S", hermes_home=str(home))
    _assert_unpublished(b)
    monkeypatch.setattr(base_db_module.sqlite3, "connect", real_connect)
    assert _schema_tables(outside) == ["outside_marker"]
    assert outside.stat().st_size > 0
    if existing:
        if not restore:
            target.unlink()
            backup.rename(target)
        inner = sqlite3.connect(str(target))
        try:
            facts = inner.execute("SELECT content FROM facts").fetchall()
        finally:
            inner.close()
        assert facts == [("existing inner fact",)]
    else:
        assert not target.exists()
        assert not (store / "memrack.db-wal").exists()


def test_home_root_swap_after_anchor_is_rejected_without_outside_writes(
    tmp_path, monkeypatch
):
    root = tmp_path
    home = root / "home"
    home.mkdir()
    outside = root / "outside"
    outside.mkdir()
    moved = root / "original-home"
    real_assert = base_db_module.assert_scope_contained

    def swap(paths):
        real_assert(paths)
        home.rename(moved)
        home.symlink_to(outside, target_is_directory=True)

    monkeypatch.setattr(base_db_module, "assert_scope_contained", swap)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S", hermes_home=str(home))
    _assert_unpublished(b)
    assert not (outside / "plugin-data").exists()
    assert list(outside.iterdir()) == []


def test_ancestor_swap_connect_exception_cleans_fresh_db_safely(
    tmp_path, monkeypatch
):
    home = tmp_path / "home"
    home.mkdir()
    moved = tmp_path / "moved"
    real_connect = sqlite3.connect

    def bad_connect(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        conn.close()
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        raise sqlite3.OperationalError("injected after file creation")

    monkeypatch.setattr(base_db_module.sqlite3, "connect", bad_connect)
    b = BaseDbBackend()
    with pytest.raises(PathLawError):
        b.initialize(session_id="S", hermes_home=str(home))
    _assert_unpublished(b)
    assert list(moved.rglob("memrack.db*")) == []


def test_ancestor_swap_during_schema_keeps_existing_facts(tmp_path, monkeypatch):
    home = tmp_path / "home"
    home.mkdir()
    seed = BaseDbBackend()
    seed.initialize(session_id="SEED", hermes_home=str(home))
    seed.write("explicit", "fact before schema swap")
    seed.shutdown()
    moved = tmp_path / "moved"
    b = BaseDbBackend()
    orig_migrate = b._migrate_fact_owners

    def swap_then_migrate(conn):
        (home / "plugin-data").rename(moved)
        (home / "plugin-data").symlink_to(moved, target_is_directory=True)
        return orig_migrate(conn)

    monkeypatch.setattr(b, "_migrate_fact_owners", swap_then_migrate)
    with pytest.raises(PathLawError):
        b.initialize(session_id="S", hermes_home=str(home))
    _assert_unpublished(b)
    existing = moved / "memrack" / "memrack.db"
    assert existing.is_file()
    assert _raw_contents(existing) == ["fact before schema swap"]


# ── review r4 regressions: poisoned rollback + invalid partial schema ─────────

def test_double_denied_commit_and_rollback_discards_connection(tmp_path):
    home = tmp_path / "home"
    b = BaseDbBackend()
    b.initialize(session_id="S", hermes_home=str(home))
    try:
        b.write("explicit", "preserved before denial")

        def deny(action, arg1, arg2, dbname, source):
            if action == sqlite3.SQLITE_TRANSACTION and arg1 in (
                "COMMIT",
                "ROLLBACK",
            ):
                return sqlite3.SQLITE_DENY
            return sqlite3.SQLITE_OK

        b._db.set_authorizer(deny)
        with pytest.raises(sqlite3.Error) as excinfo:
            b.write(
                "explicit",
                "failed double denial row",
                target_hint="probe:double-deny",
            )
        assert "not authorized" in str(excinfo.value)
        assert b._db is None
        with pytest.raises(RuntimeError, match="discarded"):
            b.get("probe:double-deny")
        with pytest.raises(RuntimeError, match="discarded"):
            b.search("failed double denial", "fts", 5)
        other = sqlite3.connect(str(home / "plugin-data" / "memrack" / "memrack.db"))
        try:
            assert other.execute(
                "SELECT COUNT(*) FROM facts WHERE content='failed double denial row'"
            ).fetchone()[0] == 0
        finally:
            other.close()
        b.shutdown()
        b.initialize(session_id="S2", hermes_home=str(home))
        assert b.search("preserved before denial", "fts", 5)
        assert b.write("explicit", "recovered after poison")["status"] == "stored"
    finally:
        b.shutdown()


def test_invalid_existing_db_is_not_partially_mutated_on_failed_init(tmp_path):
    home = tmp_path / "home"
    db = home / "plugin-data" / "memrack" / "memrack.db"
    db.parent.mkdir(parents=True)
    conn = sqlite3.connect(str(db))
    try:
        conn.execute("CREATE TABLE facts(id INTEGER PRIMARY KEY, hash TEXT)")
        conn.execute("INSERT INTO facts VALUES(1,'preserved')")
        conn.commit()
        before_journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
    finally:
        conn.close()
    b = BaseDbBackend()
    with pytest.raises(sqlite3.OperationalError, match="no such column: f.content"):
        b.initialize(session_id="S", hermes_home=str(home))
    _assert_unpublished(b)
    conn = sqlite3.connect(str(db))
    try:
        tables = sorted(
            r[0]
            for r in conn.execute(
                "SELECT name FROM sqlite_master WHERE type='table'"
                " AND name NOT LIKE 'sqlite_%'"
            )
        )
        journal = conn.execute("PRAGMA journal_mode").fetchone()[0]
        rows = conn.execute("SELECT * FROM facts").fetchall()
    finally:
        conn.close()
    assert tables == ["facts"]
    assert journal == before_journal
    assert rows == [(1, "preserved")]


# ── review r4 regressions: independent BUSY commit + literal NUL k=1 ──────────

def test_real_busy_commit_rolls_back_and_recovers_independent(tmp_path):
    b = BaseDbBackend()
    b.initialize(session_id="S", hermes_home=str(tmp_path))
    try:
        b._db.execute("PRAGMA journal_mode=DELETE")
        b._db.execute("PRAGMA busy_timeout=50")
        reader = sqlite3.connect(str(b.db_path), isolation_level=None)
        reader.execute("BEGIN")
        reader.execute("SELECT * FROM facts").fetchall()
        try:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                b.write("explicit", "busy marker row")
            assert b._db.in_transaction is False
            reader.execute("COMMIT")
        finally:
            reader.close()
        assert not b.search("busy marker row", "fts", 5)
        assert b.write("explicit", "after busy recovery")["status"] == "stored"
    finally:
        b.shutdown()


@pytest.mark.parametrize("content", ["content:\x00", "\x00", "alpha\x00beta"])
def test_fts_literal_nul_read_your_write_k1_independent(backend, content):
    out = backend.write("explicit", content)
    assert out["status"] == "stored"
    hits = backend.search(content, "fts", 1)
    assert [h["content"] for h in hits] == [content]
    assert hits[0]["target"] == out["target"]


# ── review r5 regressions: closed-peer cleanup, staged migration, fd attribution ──


def test_failed_initializer_preserves_closed_peer_thread_commit(tmp_path):
    home = tmp_path / "home"
    started = threading.Event()
    done = threading.Event()
    results = {}
    a = BaseDbBackend()
    b = BaseDbBackend()

    def conflict(conn):
        started.set()
        assert done.wait(10)
        raise RuntimeError("A fails after B closed")

    a._migrate_fact_owners = conflict

    def run_b():
        assert started.wait(10)
        try:
            b.initialize(session_id="B", hermes_home=str(home))
            results["write"] = b.write("explicit", "durable closed peer fact")
            b.shutdown()
        except BaseException as exc:  # pragma: no cover - diagnostic
            results["error"] = exc
        finally:
            done.set()

    thread = threading.Thread(target=run_b)
    thread.start()
    try:
        with pytest.raises(RuntimeError, match="A fails after B closed"):
            a.initialize(session_id="A", hermes_home=str(home))
    finally:
        thread.join(10)
    assert not thread.is_alive()
    assert "error" not in results
    assert results["write"]["status"] == "stored"
    db_path = home / "plugin-data" / "memrack" / "memrack.db"
    assert db_path.is_file()
    reopened = _open_new(home)
    try:
        hits = reopened.search("durable closed peer", "fts", 5)
        assert hits and hits[0]["content"] == "durable closed peer fact"
    finally:
        reopened.shutdown()


def test_failed_initializer_preserves_closed_peer_process_commit(tmp_path):
    home = tmp_path / "home"
    ready = tmp_path / "ready"
    go = tmp_path / "go"
    child_script = tmp_path / "child_a_closed.py"
    child_script.write_text(
        "import sys, time\n"
        "from pathlib import Path\n"
        "from memrack_core.ltm.backends.base_db import BaseDbBackend\n"
        "home, ready, go = sys.argv[1:4]\n"
        "a = BaseDbBackend()\n"
        "def conflict(conn):\n"
        "    Path(ready).write_text('1')\n"
        "    deadline = time.time() + 10\n"
        "    while not Path(go).exists() and time.time() < deadline:\n"
        "        time.sleep(0.02)\n"
        "    raise RuntimeError('process failure after peer closed')\n"
        "a._migrate_fact_owners = conflict\n"
        "try:\n"
        "    a.initialize(session_id='A', hermes_home=home)\n"
        "except RuntimeError as exc:\n"
        "    print('failed:', exc)\n"
        "else:\n"
        "    raise SystemExit('expected failure')\n",
        encoding="utf-8",
    )
    env = dict(os.environ)
    env["PYTHONPATH"] = str(_REPO_ROOT)
    env["PYTHONDONTWRITEBYTECODE"] = "1"
    child = subprocess.Popen(
        [sys.executable, str(child_script), str(home), str(ready), str(go)],
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.PIPE,
        text=True,
    )
    try:
        deadline = time.time() + 10
        while not ready.exists() and time.time() < deadline:
            assert child.poll() is None
            time.sleep(0.02)
        assert ready.exists()
        b = _open_new(home)
        try:
            assert b.write("explicit", "cross-process closed peer")["status"] == "stored"
            b.shutdown()
        except BaseException:
            b.shutdown()
            raise
        go.write_text("1", encoding="utf-8")
        stdout, stderr = child.communicate(timeout=10)
        assert child.returncode == 0, (stdout, stderr)
        assert "process failure after peer closed" in stdout
    finally:
        if child.poll() is None:
            child.kill()
            child.communicate()
    db_path = home / "plugin-data" / "memrack" / "memrack.db"
    assert db_path.is_file()
    reopened = _open_new(home)
    try:
        hits = reopened.search("cross-process closed peer", "fts", 5)
        assert hits and hits[0]["content"] == "cross-process closed peer"
    finally:
        reopened.shutdown()


@pytest.mark.parametrize("via_7afd", [False, True])
def test_staged_c0d518_mirror_plus_explicit_duplicate_survives_remove(
    tmp_path, via_7afd
):
    home = tmp_path / "home"
    old = _load_predecessor("c0d518258f")
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        mirrored = ob.on_memory_write(
            "add", "memory", "staged duplicate explicit fact", session_id="OLD"
        )
        explicit = ob.write(
            "explicit", "staged duplicate explicit fact", session_id="OLD"
        )
        assert mirrored["status"] == "stored"
        assert explicit["status"] == "duplicate"
        explicit_target = explicit["target"]
    finally:
        ob.shutdown()
    if via_7afd:
        mid = _load_predecessor("7afd169110")
        mb = mid()
        mb.initialize(session_id="MID", hermes_home=str(home))
        try:
            assert mb._db.execute(
                "SELECT owner FROM fact_owners ORDER BY owner"
            ).fetchall() == [("builtin:memory",)]
        finally:
            mb.shutdown()
    b = _open_new(home)
    try:
        assert _owners(b, explicit["id"]) == {"write", "builtin:memory"}
        out = b.on_memory_write(
            "remove", "memory", "staged duplicate explicit fact", session_id="NEW"
        )
        assert out["status"] == "removed" and out["removed"] == 1
        assert b.get(explicit_target)["content"] == "staged duplicate explicit fact"
        assert _owners(b, explicit["id"]) == {"write"}
    finally:
        b.shutdown()
    reopened = _open_new(home)
    try:
        assert reopened.get(explicit_target)["content"] == "staged duplicate explicit fact"
        assert _owners(reopened, explicit["id"]) == {"write"}
    finally:
        reopened.shutdown()


@pytest.mark.parametrize("via_7afd", [False, True])
def test_staged_c0d518_whitespace_source_never_crosses_remove(tmp_path, via_7afd):
    home = tmp_path / "home"
    old = _load_predecessor("c0d518258f")
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        spaced = ob.on_memory_write(
            "add", "memory ", "staged spaced source fact", session_id="OLD"
        )
        plain = ob.on_memory_write(
            "add", "memory", "staged plain source fact", session_id="OLD"
        )
        assert spaced["status"] == "stored" and plain["status"] == "stored"
    finally:
        ob.shutdown()
    if via_7afd:
        mid = _load_predecessor("7afd169110")
        mb = mid()
        mb.initialize(session_id="MID", hermes_home=str(home))
        try:
            owners = mb._db.execute(
                "SELECT owner FROM fact_owners WHERE fact_id=? ORDER BY owner",
                (spaced["id"],),
            ).fetchall()
            # intermediate migration normalized trailing whitespace
            assert owners == [("builtin:memory",)]
        finally:
            mb.shutdown()
    b = _open_new(home)
    try:
        assert _owners(b, spaced["id"]) == {"write", "builtin:memory "}
        assert "builtin:memory" not in _owners(b, spaced["id"])
        wrong = b.on_memory_write(
            "remove", "memory", "staged spaced source fact", session_id="NEW"
        )
        assert wrong["status"] == "not_found" and wrong["removed"] == 0
        assert b.get(spaced["target"])["content"] == "staged spaced source fact"
        exact = b.on_memory_write(
            "remove", "memory ", "staged spaced source fact", session_id="NEW"
        )
        assert exact["status"] == "removed" and exact["removed"] == 1
        assert b.get(spaced["target"])["content"] == "staged spaced source fact"
        assert _owners(b, spaced["id"]) == {"write"}
        assert b.get(plain["target"])["content"] == "staged plain source fact"
    finally:
        b.shutdown()
    reopened = _open_new(home)
    try:
        assert _owners(reopened, spaced["id"]) == {"write"}
        assert reopened.get(spaced["target"])["content"] == "staged spaced source fact"
    finally:
        reopened.shutdown()


def test_staged_intermediate_owners_are_conservative_and_idempotent(tmp_path):
    home = tmp_path / "home"
    old = _load_predecessor("c0d518258f")
    ob = old()
    ob.initialize(session_id="OLD", hermes_home=str(home))
    try:
        shared = ob.on_memory_write(
            "add", "memory", "shared staged all owners", session_id="OLD"
        )
        ob.write("explicit", "shared staged all owners", session_id="OLD")
        archive = ob.on_memory_write(
            "add", "memory#archive", "archive staged owner", session_id="OLD"
        )
        plain = ob.write("explicit", "plain staged explicit", session_id="OLD")
    finally:
        ob.shutdown()
    mid = _load_predecessor("7afd169110")
    mb = mid()
    mb.initialize(session_id="MID", hermes_home=str(home))
    mb.shutdown()
    snapshots = []
    for _ in range(2):
        b = _open_new(home)
        try:
            snapshots.append(
                b._db.execute(
                    "SELECT fact_id, owner FROM fact_owners ORDER BY fact_id, owner"
                ).fetchall()
            )
            for fact_id in (shared["id"], archive["id"], plain["id"]):
                assert "write" in _owners(b, fact_id)
        finally:
            b.shutdown()
    assert snapshots[0] == snapshots[1]
    assert snapshots[0] == [
        (shared["id"], "builtin:memory"),
        (shared["id"], "write"),
        (archive["id"], "builtin:memory#archive"),
        (archive["id"], "write"),
        (plain["id"], "write"),
    ]


def test_unrelated_concurrent_thread_fd_does_not_break_initialize(tmp_path, monkeypatch):
    home = tmp_path / "home"
    other = tmp_path / "unrelated.bin"
    other.write_bytes(b"benign")
    ready = threading.Event()
    opened = threading.Event()
    fds = []

    def keeper():
        assert ready.wait(10)
        fds.append(os.open(other, os.O_RDWR))
        opened.set()

    thread = threading.Thread(target=keeper)
    thread.start()
    real_connect = base_db_module.sqlite3.connect

    def hooked(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        ready.set()
        assert opened.wait(10)
        return conn

    monkeypatch.setattr(base_db_module.sqlite3, "connect", hooked)
    b = BaseDbBackend()
    try:
        b.initialize(session_id="S", hermes_home=str(home))
        assert b.write("explicit", "thread safe fd")["status"] == "stored"
    finally:
        thread.join(10)
        for fd in fds:
            os.close(fd)
        b.shutdown()


def test_parallel_initialization_different_homes_with_real_threads(tmp_path, monkeypatch):
    barrier = threading.Barrier(2, timeout=10)
    real_connect = base_db_module.sqlite3.connect

    def hooked(*args, **kwargs):
        conn = real_connect(*args, **kwargs)
        barrier.wait()
        return conn

    backends = [BaseDbBackend(), BaseDbBackend()]
    results = [None, None]

    def worker(index):
        try:
            backends[index].initialize(
                session_id=f"S{index}", hermes_home=str(tmp_path / str(index))
            )
            results[index] = "SUCCESS"
        except BaseException as exc:  # pragma: no cover - diagnostic
            results[index] = f"{type(exc).__name__}: {exc}"

    monkeypatch.setattr(base_db_module.sqlite3, "connect", hooked)
    threads = [threading.Thread(target=worker, args=(i,)) for i in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(10)
    try:
        for thread in threads:
            assert not thread.is_alive()
        assert results == ["SUCCESS", "SUCCESS"]
        for index, b in enumerate(backends):
            assert b.write("explicit", f"home {index}")["status"] == "stored"
    finally:
        for b in backends:
            b.shutdown()
