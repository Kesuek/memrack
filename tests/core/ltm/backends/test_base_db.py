"""tests/core/ltm/backends/test_base_db.py — contract tests for the base-db backend (L2)."""

import hashlib
import json
import logging
import sqlite3

import pytest

from memrack_core.kernel.contracts import utc_now_iso, valid_ts
from memrack_core.kernel.paths import scope_paths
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
