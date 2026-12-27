"""tests/core/ltm/backends/test_wiki.py — contract tests for the wiki backend (L5).

Markdown tree: stat-first page index (mtime/size), tombstones, snippets,
token-AND, title boost, get()/put() with sha256 revisions and path containment.
No Hermes runtime, no provider wrapper.
"""

import hashlib
import os
import stat

import pytest

from memrack_core.kernel.contracts import valid_ts
from memrack_core.ltm.backends.wiki import WikiBackend, WikiIndex, export_backend
from memrack_core.ltm.sdk import MemrackBackend

PAGE_A = "# Relay\n\nIOWAP-Cluster laeuft auf LXC 903."
PAGE_B = "# HA\n\nToken rotiert jaehrlich.\nRelay haengt dran."


def _sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


@pytest.fixture()
def wiki_root(tmp_path):
    root = tmp_path / "wiki"
    root.mkdir()
    (root / "a.md").write_text(PAGE_A, encoding="utf-8")
    (root / "sub").mkdir()
    (root / "sub" / "b.md").write_text(PAGE_B, encoding="utf-8")
    return root


@pytest.fixture()
def backend(wiki_root):
    b = WikiBackend()
    b.initialize(session_id="W1", provider_config={"wiki_root": str(wiki_root)})
    yield b
    b.shutdown()


# ── surface / card ────────────────────────────────────────────────────────────


def test_card_fields():
    e = WikiBackend()
    assert e.name == "wiki"
    assert e.best_for and e.limits
    assert e.search_modes == ("fts",)
    assert e.built_in is True
    assert isinstance(e, MemrackBackend)
    assert e.card_modes() == ("fts",)


def test_capabilities_are_get_and_put_only():
    e = WikiBackend()
    for name in ("get", "put", "search"):
        assert callable(getattr(e, name))
    for name in ("write", "add_source", "ingest_status", "remove_source", "touch",
                 "tool_schemas", "handle_tool_call", "writeable", "export"):
        assert not hasattr(e, name), f"wiki must not expose {name}"


def test_factory_returns_backend():
    assert isinstance(export_backend(), WikiBackend)


def test_default_wiki_root_is_home_wiki_main(tmp_path, monkeypatch):
    monkeypatch.setenv("HOME", str(tmp_path))
    b = WikiBackend()
    b.initialize(session_id="W1")
    try:
        assert b.root == (tmp_path / "wiki" / "main").resolve()
        assert b.card_modes() == ("fts",)  # a missing tree is an empty index, not a gap
        assert b.search("anything", "fts", 8) == []
    finally:
        b.shutdown()


def test_wiki_root_from_provider_config(backend, wiki_root):
    assert backend.root == wiki_root.resolve()


# ── index ─────────────────────────────────────────────────────────────────────


def test_fts_hit_page_with_target_and_snippet(backend):
    hits = backend.search("IOWAP LXC", "fts", 8)
    assert len(hits) == 1
    h = hits[0]
    assert h["backend"] == "wiki"
    assert h["kind"] == "page"
    assert h["rank"] == 1
    assert h["target"] == "wiki:a.md:L3"
    assert "IOWAP" in h["snippet"]
    assert valid_ts(h["ts"])


def test_and_semantics_excludes_pages_missing_a_token(backend):
    hits = backend.search("Token rotiert", "fts", 8)
    assert [h["target"] for h in hits] == ["wiki:sub/b.md:L3"]


def test_title_boost_orders_first(backend):
    hits = backend.search("Relay", "fts", 8)
    assert len(hits) == 2
    assert hits[0]["target"].startswith("wiki:a.md:")
    assert hits[0]["rank"] == 1 and hits[1]["rank"] == 2


def test_unknown_mode_raises(backend):
    with pytest.raises(ValueError):
        backend.search("x", "vec", 8)


def test_search_before_initialize_raises():
    e = WikiBackend()
    with pytest.raises(RuntimeError):
        e.search("x", "fts", 8)


def test_invalid_k_raises(backend):
    for bad in (0, -3, True, "8", None):
        with pytest.raises(ValueError):
            backend.search("x", "fts", bad)


def test_tokenless_query_returns_empty(backend):
    assert backend.search("", "fts", 8) == []
    assert backend.search("a", "fts", 8) == []  # single-char tokens are ignored


def test_rescan_picks_up_new_page(backend, wiki_root):
    assert backend._index.pages == 2
    (wiki_root / "c.md").write_text("# Neu\n\nFrischer Inhalt fuer den Pass.",
                                    encoding="utf-8")
    assert backend._index.rescan() == 1
    assert backend._index.last_rescan["new"] == ["c.md"]
    hits = backend.search("Frischer Inhalt", "fts", 8)
    assert hits and hits[0]["target"] == "wiki:c.md:L3"


def test_rescan_detects_changed_page(backend, wiki_root):
    page = wiki_root / "a.md"
    page.write_text("# Relay\n\nDer Hafen wurde verlegt.", encoding="utf-8")
    st = page.stat()
    os.utime(page, (st.st_atime, st.st_mtime + 5))
    assert backend._index.rescan() == 1
    assert backend._index.last_rescan["changed"] == ["a.md"]
    assert backend.search("Hafen", "fts", 8)[0]["target"] == "wiki:a.md:L3"


def test_rescan_tombstones_deleted_page(backend, wiki_root):
    (wiki_root / "a.md").unlink()
    assert backend._index.rescan() == 1
    assert backend._index.last_rescan["deleted"] == ["a.md"]
    assert backend._index.pages == 1
    assert backend.search("IOWAP", "fts", 8) == []


def test_rescan_is_stat_first_unchanged_pages_are_not_read(backend):
    backend._index.rescan()  # warm the cache
    backend._index.rescan()
    assert backend._index.last_rescan["reads"] == 0
    assert backend._index.last_rescan["new"] == []
    assert backend._index.last_rescan["changed"] == []


def test_rescan_reports_reads_only_for_changed_pages(backend, wiki_root):
    page = wiki_root / "a.md"
    page.write_text(PAGE_A + " extra", encoding="utf-8")
    st = page.stat()
    os.utime(page, (st.st_atime, st.st_mtime + 5))
    backend._index.rescan()
    assert backend._index.last_rescan["reads"] == 1


def test_missing_root_is_an_empty_index(tmp_path):
    idx = WikiIndex(tmp_path / "does-not-exist")
    assert idx.pages == 0
    assert idx.rescan() == 0
    assert idx.search("anything", "fts", 8) == []


def test_index_search_unknown_mode_raises(wiki_root):
    idx = WikiIndex(wiki_root)
    with pytest.raises(ValueError):
        idx.search("x", "vec", 8)


# ── get ───────────────────────────────────────────────────────────────────────


def test_get_returns_whole_page_with_sha256_rev(backend):
    doc = backend.get("wiki:a.md")
    assert doc is not None
    assert doc["target"] == "wiki:a.md"
    assert doc["kind"] == "page"
    assert doc["content"] == PAGE_A
    assert doc["rev"] == _sha(PAGE_A)
    assert valid_ts(doc["ts"])


def test_get_accepts_line_anchor_and_canonicalizes_target(backend):
    hit = backend.search("IOWAP LXC", "fts", 8)[0]
    assert hit["target"] == "wiki:a.md:L3"
    doc = backend.get(hit["target"])
    assert doc is not None
    assert doc["target"] == "wiki:a.md"
    assert doc["content"] == PAGE_A
    assert doc["rev"] == _sha(PAGE_A)


def test_get_nested_page(backend):
    doc = backend.get("wiki:sub/b.md:L3")
    assert doc["target"] == "wiki:sub/b.md"
    assert doc["content"] == PAGE_B


def test_get_missing_or_invalid_targets_return_none(backend):
    assert backend.get("wiki:nope.md") is None
    assert backend.get("wiki:sub/nope.md:L4") is None
    assert backend.get("conformance-missing-target-xyz") is None
    assert backend.get("wiki:") is None
    assert backend.get("") is None
    assert backend.get(None) is None
    assert backend.get("wiki:notes.txt") is None


def test_get_escape_raises(backend, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("secret", encoding="utf-8")
    with pytest.raises(ValueError):
        backend.get("wiki:../outside.md")


def test_get_reflects_external_edits(backend, wiki_root):
    page = wiki_root / "a.md"
    page.write_text("# Relay\n\nGanz neuer Stand.", encoding="utf-8")
    st = page.stat()
    os.utime(page, (st.st_atime, st.st_mtime + 5))
    doc = backend.get("wiki:a.md")
    assert doc["content"] == "# Relay\n\nGanz neuer Stand."
    assert doc["rev"] == _sha(doc["content"])


def test_get_before_initialize_raises():
    e = WikiBackend()
    with pytest.raises(RuntimeError):
        e.get("wiki:a.md")


# ── put ───────────────────────────────────────────────────────────────────────


def test_put_creates_new_page(backend, wiki_root):
    content = "# Fresh\n\nnew page body\n"
    out = backend.put("wiki:fresh.md", content)
    assert out["status"] == "created"
    assert out["target"] == "wiki:fresh.md"
    assert out["rev"] == _sha(content)
    path = wiki_root / "fresh.md"
    assert path.read_text(encoding="utf-8") == content
    assert stat.S_IMODE(path.stat().st_mode) == 0o644


def test_put_result_is_immediately_visible(backend, wiki_root):
    backend.put("wiki:fresh.md", "# Fresh\n\nThe quasar draft is readable.\n")
    hits = backend.search("quasar", "fts", 8)
    assert [h["target"] for h in hits] == ["wiki:fresh.md:L3"]
    doc = backend.get("wiki:fresh.md")
    assert doc["rev"] == _sha(doc["content"])
    assert "quasar draft" in doc["content"]


def test_put_created_then_written_with_matching_rev(backend, wiki_root):
    first = backend.put("wiki:fresh.md", "# One\n\nv1 body\n")
    assert first["status"] == "created"
    second = backend.put(
        "wiki:fresh.md", "# One\n\nv2 body\n", base_rev=first["rev"]
    )
    assert second["status"] == "written"
    assert second["target"] == "wiki:fresh.md"
    assert second["rev"] == _sha("# One\n\nv2 body\n")
    assert (wiki_root / "fresh.md").read_text(encoding="utf-8") == "# One\n\nv2 body\n"


def test_put_conflict_on_stale_base_rev(backend, wiki_root):
    before = (wiki_root / "a.md").read_text(encoding="utf-8")
    stale = backend.put("wiki:a.md", "replacement", base_rev="0" * 64)
    assert stale["status"] == "conflict"
    assert stale["target"] == "wiki:a.md"
    assert stale["rev"] == _sha(before)
    assert (wiki_root / "a.md").read_text(encoding="utf-8") == before


def test_put_conflict_on_missing_base_rev_when_page_exists(backend, wiki_root):
    before = (wiki_root / "a.md").read_text(encoding="utf-8")
    out = backend.put("wiki:a.md", "replacement")
    assert out["status"] == "conflict"
    assert out["rev"] == _sha(before)
    assert (wiki_root / "a.md").read_text(encoding="utf-8") == before


def test_put_conflict_when_page_missing_but_base_rev_given(backend, wiki_root):
    out = backend.put("wiki:fresh.md", "body", base_rev=_sha("body"))
    assert out["status"] == "conflict"
    assert out["target"] == "wiki:fresh.md"
    assert out["rev"] is None
    assert not (wiki_root / "fresh.md").exists()


def test_put_strips_line_anchor_and_targets_the_page(backend, wiki_root):
    out = backend.put("wiki:a.md:L3", "# Relay\n\nv2\n")
    assert out["status"] == "conflict"  # exists without a base_rev
    assert out["target"] == "wiki:a.md"
    fresh = backend.put("wiki:fresh.md:L9", "# Fresh\n\nfrom an anchor\n")
    assert fresh["status"] == "created"
    assert fresh["target"] == "wiki:fresh.md"
    assert (wiki_root / "fresh.md").read_text(encoding="utf-8") == "# Fresh\n\nfrom an anchor\n"


def test_put_accepts_bare_relative_target(backend, wiki_root):
    out = backend.put("sub/c.md", "# Sub\n\nnested body\n")
    assert out["status"] == "created"
    assert out["target"] == "wiki:sub/c.md"
    assert (wiki_root / "sub" / "c.md").read_text(encoding="utf-8") == "# Sub\n\nnested body\n"
    assert backend.get("wiki:sub/c.md")["rev"] == out["rev"]


def test_put_preserves_existing_file_mode(backend, wiki_root):
    page = wiki_root / "a.md"
    os.chmod(page, 0o640)
    out = backend.put("wiki:a.md", "# Relay\n\nv2\n", base_rev=_sha(PAGE_A))
    assert out["status"] == "written"
    assert stat.S_IMODE(page.stat().st_mode) == 0o640


def test_put_escape_raises_and_writes_nothing(backend, tmp_path):
    with pytest.raises(ValueError):
        backend.put("wiki:../escape.md", "evil")
    assert not (tmp_path / "escape.md").exists()


def test_put_symlink_escape_raises(backend, wiki_root, tmp_path):
    outside = tmp_path / "outside.md"
    outside.write_text("untouched", encoding="utf-8")
    (wiki_root / "link.md").symlink_to(outside)
    with pytest.raises(ValueError):
        backend.put("wiki:link.md", "evil", base_rev=_sha("untouched"))
    assert outside.read_text(encoding="utf-8") == "untouched"
    assert (wiki_root / "link.md").is_symlink()


def test_put_non_md_target_raises(backend, wiki_root):
    for target in ("wiki:notes.txt", "wiki:notes", "wiki:sub/notes.rst"):
        with pytest.raises(ValueError):
            backend.put(target, "body")
    assert list(wiki_root.glob("*.txt")) == []


def test_put_rejects_non_string_content(backend, wiki_root):
    for bad in (None, b"bytes", 42, ["x"]):
        with pytest.raises(ValueError):
            backend.put("wiki:fresh.md", bad)
    assert not (wiki_root / "fresh.md").exists()


def test_put_rejects_empty_target(backend):
    for bad in ("", "wiki:", None, 42):
        with pytest.raises(ValueError):
            backend.put(bad, "body")


def test_put_creates_nested_directories(backend, wiki_root):
    out = backend.put("wiki:deep/dir/page.md", "# Deep\n\nzirconium body\n")
    assert out["status"] == "created"
    assert (wiki_root / "deep" / "dir" / "page.md").is_file()
    assert backend.search("zirconium", "fts", 8)[0]["target"] == "wiki:deep/dir/page.md:L3"


def test_put_before_initialize_raises():
    e = WikiBackend()
    with pytest.raises(RuntimeError):
        e.put("wiki:a.md", "body")


def test_put_then_rescan_keeps_index_consistent(backend, wiki_root):
    backend.put("wiki:fresh.md", "# Fresh\n\npersisted body\n")
    backend._index.rescan()
    assert backend._index.last_rescan["changed"] == []
    assert backend._index.last_rescan["new"] == []
    assert backend.get("wiki:fresh.md")["content"] == "# Fresh\n\npersisted body\n"


def test_shutdown_is_idempotent(backend):
    backend.shutdown()
    backend.shutdown()
    with pytest.raises(RuntimeError):
        backend.search("x", "fts", 8)


def test_index_does_not_walk_symlinked_dirs_out_of_root(backend, wiki_root, tmp_path):
    outside_dir = tmp_path / "outside"
    outside_dir.mkdir()
    (outside_dir / "leak.md").write_text("# Leak\n\nhidden quasar text", encoding="utf-8")
    (wiki_root / "linkdir").symlink_to(outside_dir, target_is_directory=True)
    hits = backend.search("quasar", "fts", 8)
    assert hits == []
