"""tests/core/ltm/backends/test_vec.py — contract tests for the vec backend (L5).

A deterministic injected embedder (token-hash bag-of-words) drives the real
sqlite-vec store; no ollama, no network. Degradation is exercised by hiding
the optional sqlite_vec module.
"""

import hashlib
import math
import re
import sys

import pytest

import memrack_core.ltm.backends.vec as vec_module
from memrack_core.kernel.contracts import valid_ts
from memrack_core.ltm.backends.vec import (
    VecBackend,
    _sidecar_context,
    chunk_text,
    export_backend,
)
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.conformance import assert_conformant
from memrack_core.ltm.sdk import MemrackBackend

_DIM = 16


def _hash_vec(text: str) -> list[float]:
    vec = [0.0] * _DIM
    for tok in re.findall(r"[\w\-]+", text.lower()):
        bucket = int(hashlib.sha256(tok.encode("utf-8")).hexdigest()[:8], 16) % _DIM
        vec[bucket] += 1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


class FakeEmbedder:
    """Deterministic embedder: same text → same vector, every time."""

    def __init__(self, dim=_DIM):
        self.dim = dim
        self.calls: list[list[str]] = []

    def __call__(self, texts):
        batch = list(texts)
        self.calls.append(batch)
        return [_hash_vec(t) for t in batch]


@pytest.fixture()
def embedder():
    return FakeEmbedder()


@pytest.fixture()
def vec(tmp_path, embedder):
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V1", hermes_home=str(tmp_path / "hermes-home"))
    yield b
    b.shutdown()


# ── surface / card ────────────────────────────────────────────────────────────


def test_card_fields():
    e = VecBackend()
    assert e.name == "vec"
    assert e.best_for and e.limits
    assert e.search_modes == ("vec",)
    assert e.built_in is True
    assert isinstance(e, MemrackBackend)
    assert e.card_modes() == ()  # nothing is carried before initialize


def test_capabilities_exclude_write_and_put():
    e = VecBackend()
    for name in ("write", "put", "writeable", "export",
                 "tool_schemas", "handle_tool_call"):
        assert not hasattr(e, name), f"vec must not expose {name}"
    for name in ("search", "get", "add_source", "ingest_status",
                 "remove_source", "touch", "card_modes"):
        assert callable(getattr(e, name))


def test_factory_returns_backend():
    assert isinstance(export_backend(), VecBackend)


def test_ready_backend_carries_vec_mode(vec):
    assert vec.card_modes() == ("vec",)
    assert vec._vec_gap == ""
    card = card_for_backend(vec)
    assert card.modes == ["vec"]
    assert card.env_gap is None
    assert card.ingest is True and card.pages is False and card.write is False


def test_no_ingest_jobs_ddl_in_store(vec):
    tables = {r[0] for r in vec._store.execute(
        "SELECT name FROM sqlite_master WHERE type IN ('table','view')").fetchall()}
    assert {"vecchunks", "chunk_heat", "idx_meta"} <= tables
    assert "facts_vec2" in tables  # the vec0 embedding table


# ── chunking ──────────────────────────────────────────────────────────────────


def test_chunk_text_splits_on_sentence_boundaries():
    text = " ".join(f"Sentence number {i} is here." for i in range(12))
    chunks = chunk_text(text, chunk_chars=80)
    assert len(chunks) > 1
    assert all(len(c) <= 80 for c in chunks)
    assert chunks[0].endswith(".")


def test_chunk_text_hard_splits_an_overlong_sentence():
    text = "x" * 260
    chunks = chunk_text(text, chunk_chars=50)
    assert len(chunks) == 6
    assert all(len(c) <= 50 for c in chunks)


def test_chunk_text_empty_input_has_no_chunks():
    assert chunk_text("") == []
    assert chunk_text("   \n  ") == []


def test_chunk_text_overlap_carries_the_previous_tail():
    text = " ".join(f"Line {i} carries words." for i in range(6))
    plain = chunk_text(text, chunk_chars=50, chunk_overlap=0)
    overlapped = chunk_text(text, chunk_chars=50, chunk_overlap=10)
    assert len(overlapped) == len(plain)
    assert overlapped[1].startswith(plain[0][-10:].strip())


def test_chunk_text_clamps_chunk_chars():
    assert chunk_text("short text", chunk_chars=1) == ["short text"]
    assert all(len(c) <= 8000 for c in chunk_text("y" * 9000, chunk_chars=99999))


# ── add_source / ingest status ────────────────────────────────────────────────


def test_add_source_contract_fields(vec):
    out = vec.add_source("note:alpha", text="Alpha carries the relay address.")
    assert out["status"] == "ingested"
    assert out["source_ref"] == "note:alpha"
    assert out["chunks_total"] == 1
    assert out["chunks_done"] == 1
    assert out["replaced"] == 0


def test_add_source_multi_chunk_counts(vec, embedder):
    text = " ".join(f"Fact {i} describes the relay." for i in range(40))
    out = vec.add_source("note:long", text=text, chunk_chars=60)
    assert out["chunks_total"] > 1
    assert out["chunks_done"] == out["chunks_total"]


def test_add_source_requires_exactly_one_of_text_and_path(vec, tmp_path):
    with pytest.raises(ValueError):
        vec.add_source("ref", text="x", path=str(tmp_path / "x.md"))
    with pytest.raises(ValueError):
        vec.add_source("ref")
    with pytest.raises(ValueError):
        vec.add_source("ref", text=None, path=None)


def test_add_source_validates_source_ref(vec):
    for bad in ("", "   ", None, 42, ["x"]):
        with pytest.raises(ValueError):
            vec.add_source(bad, text="some text")


def test_add_source_rejects_empty_text(vec):
    for bad in ("", "   \n "):
        with pytest.raises(ValueError):
            vec.add_source("ref:empty", text=bad)


def test_add_source_rejects_non_string_text(vec):
    for bad in (b"bytes", 42, ["x"]):
        with pytest.raises(ValueError):
            vec.add_source("ref:bad", text=bad)


def test_reingest_replaces_chunks_of_the_same_source(vec):
    first = vec.add_source("note:swap", text="Alpha mentions the harbour only.")
    assert first["status"] == "ingested"
    second = vec.add_source("note:swap", text="Beta mentions the mine only.")
    assert second["status"] == "ingested"
    rows = vec._store.execute(
        "SELECT content FROM vecchunks WHERE source_ref = 'note:swap'").fetchall()
    blob = " ".join(r[0] for r in rows)
    assert "mine" in blob and "harbour" not in blob
    assert len(rows) == second["chunks_total"]
    assert second["replaced"] == first["chunks_total"]


def test_reingest_keeps_other_sources_intact(vec):
    vec.add_source("note:a", text="Alpha text about relays.")
    vec.add_source("note:b", text="Beta text about turbines.")
    vec.add_source("note:a", text="Alpha replaced text about relays.")
    refs = {r[0] for r in vec._store.execute(
        "SELECT DISTINCT source_ref FROM vecchunks").fetchall()}
    assert refs == {"note:a", "note:b"}


def test_ingest_status_unknown_source_is_none(vec):
    assert vec.ingest_status("note:missing") is None
    assert vec.ingest_status("") is None
    assert vec.ingest_status(None) is None


def test_ingest_status_after_ingest(vec):
    vec.add_source("note:status", text="Status query source text.")
    status = vec.ingest_status("note:status")
    assert status["source_ref"] == "note:status"
    assert status["status"] == "ingested"
    assert status["chunks_total"] == 1
    assert status["chunks_done"] == 1


def test_ingest_status_after_reingest_tracks_the_new_count(vec):
    vec.add_source("note:grow", text="One short sentence.")
    big = " ".join(f"Sentence {i} adds detail." for i in range(30))
    vec.add_source("note:grow", text=big, chunk_chars=60)
    status = vec.ingest_status("note:grow")
    assert status["chunks_total"] > 1
    assert status["chunks_total"] == status["chunks_done"]


def test_remove_source_deletes_chunks_and_heat(vec):
    vec.add_source("note:gone", text="Removable relay text.")
    hit = vec.search("Removable", "vec", 8)[0]
    vec.touch([hit["id"]])
    out = vec.remove_source("note:gone")
    assert out["status"] == "removed"
    assert out["source_ref"] == "note:gone"
    assert out["chunks_removed"] == 1
    assert vec.ingest_status("note:gone") is None
    assert vec.search("Removable", "vec", 8) == []
    assert vec._store.execute("SELECT COUNT(*) FROM chunk_heat").fetchone()[0] == 0


def test_remove_source_unknown_reports_not_found(vec):
    out = vec.remove_source("note:never")
    assert out["status"] == "not_found"
    assert out["chunks_removed"] == 0
    with pytest.raises(ValueError):
        vec.remove_source("")
    with pytest.raises(ValueError):
        vec.remove_source(None)


def test_remove_source_leaves_other_sources(vec):
    vec.add_source("note:keep", text="Kept relay text.")
    vec.add_source("note:drop", text="Dropped relay text.")
    vec.remove_source("note:drop")
    hits = vec.search("Kept", "vec", 8)
    assert hits and hits[0]["source_ref"] == "note:keep"


# ── search ────────────────────────────────────────────────────────────────────


def test_search_returns_ranked_knn_hits(vec):
    vec.add_source("note:a", text="Alpha mentions the harbour only.")
    vec.add_source("note:b", text="Beta mentions the turbine only.")
    hits = vec.search("turbine Beta", "vec", 8)
    assert hits
    top = hits[0]
    assert top["backend"] == "vec"
    assert top["kind"] == "doc"
    assert top["rank"] == 1
    assert top["source_ref"] == "note:b"
    assert top["chunk_idx"] == 0
    assert top["target"] == top["ref"] == "vec:note:b#c0"
    assert "turbine" in top["content"]
    assert isinstance(top["distance"], float)
    assert isinstance(top["id"], int) and top["chunk_id"] == top["id"]
    assert valid_ts(top["ts"])


def test_search_is_deterministic_across_repeated_queries(vec):
    vec.add_source("note:a", text="Alpha mentions the harbour only.")
    vec.add_source("note:b", text="Beta mentions the turbine only.")
    first = [h["target"] for h in vec.search("harbour", "vec", 8)]
    second = [h["target"] for h in vec.search("harbour", "vec", 8)]
    assert first == second


def test_search_k_limits_hits(vec):
    vec.add_source("note:a", text="Alpha mentions the harbour only.")
    vec.add_source("note:b", text="Beta mentions the turbine only.")
    assert len(vec.search("harbour", "vec", 1)) == 1


def test_search_unknown_mode_raises(vec):
    with pytest.raises(ValueError):
        vec.search("x", "fts", 8)


def test_search_invalid_k_raises(vec):
    for bad in (0, -1, True, "8", None):
        with pytest.raises(ValueError):
            vec.search("x", "vec", bad)


def test_search_blank_query_returns_empty(vec):
    assert vec.search("", "vec", 8) == []
    assert vec.search("   ", "vec", 8) == []


def test_search_empty_store_returns_empty(vec):
    assert vec.search("anything", "vec", 8) == []


def test_search_before_initialize_raises(embedder):
    with pytest.raises(RuntimeError):
        VecBackend(embedder=embedder).search("x", "vec", 8)


def test_search_embeds_in_batches(tmp_path):
    b = VecBackend(embedder=FakeEmbedder())
    b.initialize(
        session_id="V2",
        hermes_home=str(tmp_path / "home"),
        provider_config={"vec_backfill_batch": 1},
    )
    try:
        out = b.add_source("note:batch", text=" ".join(
            f"Sentence {i} is about relays." for i in range(6)), chunk_chars=60)
        assert out["chunks_total"] > 1
        data_calls = b._embedder.calls[1:]  # first call is the dimension probe
        assert len(data_calls) == out["chunks_total"]
        assert all(len(batch) == 1 for batch in data_calls)
    finally:
        b.shutdown()


# ── get ───────────────────────────────────────────────────────────────────────


def test_get_chunk_roundtrip_from_search_hit(vec):
    vec.add_source("note:round", text="Roundtrip relay chunk text.")
    hit = vec.search("Roundtrip", "vec", 8)[0]
    doc = vec.get(hit["target"])
    assert doc is not None
    assert doc["target"] == hit["target"]
    assert doc["kind"] == "doc"
    assert doc["content"] == hit["content"]
    assert doc["rev"] is None
    assert doc["meta"]["source_ref"] == "note:round"
    assert doc["meta"]["chunk_id"] == hit["id"]


def test_get_missing_or_malformed_targets_return_none(vec):
    assert vec.get("vec:note:missing#c0") is None
    assert vec.get("vec:note:missing") is None
    assert vec.get("conformance-missing-target-xyz") is None
    assert vec.get("") is None
    assert vec.get(None) is None
    assert vec.get("vec:#c0") is None


def test_get_second_chunk_by_index(vec):
    text = " ".join(f"Sentence {i} carries relay detail." for i in range(30))
    out = vec.add_source("note:multi", text=text, chunk_chars=60)
    assert out["chunks_total"] > 1
    doc = vec.get("vec:note:multi#c1")
    assert doc is not None
    assert doc["meta"]["chunk_idx"] == 1


def test_get_before_initialize_raises(embedder):
    with pytest.raises(RuntimeError):
        VecBackend(embedder=embedder).get("vec:note:x#c0")


# ── touch ─────────────────────────────────────────────────────────────────────


def test_touch_increments_own_heat_counter(vec):
    vec.add_source("note:heat", text="Heat relay chunk text.")
    hit = vec.search("Heat", "vec", 8)[0]
    assert hit["hits"] == 0
    assert vec.touch([hit["id"]]) == 1
    assert vec.touch([hit["id"]]) == 1
    assert vec.search("Heat", "vec", 8)[0]["hits"] == 2
    assert vec.get(hit["target"])["hits"] == 2


def test_touch_ignores_garbage_ids(vec):
    vec.add_source("note:heat", text="Heat relay chunk text.")
    hit = vec.search("Heat", "vec", 8)[0]
    assert vec.touch(["nope", None, hit["id"], True, -5]) == 1
    assert vec.touch([]) == 0


def test_touch_rejects_non_iterable(vec):
    for bad in (None, 42, "abc"):
        with pytest.raises(ValueError):
            vec.touch(bad)


# ── honest degradation ────────────────────────────────────────────────────────


def test_missing_sqlite_vec_degrades_honestly(tmp_path, monkeypatch):
    monkeypatch.setitem(sys.modules, "sqlite_vec", None)
    b = VecBackend(embedder=FakeEmbedder())
    b.initialize(session_id="V3", hermes_home=str(tmp_path / "home"))
    try:
        assert b.card_modes() == ()
        assert "sqlite-vec" in b._vec_gap
        card = card_for_backend(b)
        assert card.modes == []
        assert card.env_gap and "sqlite-vec" in card.env_gap
        with pytest.raises(RuntimeError):
            b.add_source("note:x", text="some text")
        with pytest.raises(ValueError):
            b.search("x", "vec", 8)
        assert b.get("vec:note:x#c0") is None
        assert b.ingest_status("note:x") is None
    finally:
        b.shutdown()


def test_missing_embedder_degrades_honestly(tmp_path):
    b = VecBackend()
    b.initialize(
        session_id="V4",
        hermes_home=str(tmp_path / "home"),
        provider_config={"embedding_endpoint": "openai", "embedding_base_url": ""},
    )
    try:
        assert b.card_modes() == ()
        assert "embedding_base_url" in b._vec_gap
        card = card_for_backend(b)
        assert card.modes == [] and card.env_gap == b._vec_gap
        with pytest.raises(RuntimeError, match="not ready"):
            b.add_source("note:y", text="some text")
        with pytest.raises(ValueError, match="not available"):
            b.search("y", "vec", 8)
    finally:
        b.shutdown()


def test_uninitialized_backend_reports_gap():
    b = VecBackend(embedder=FakeEmbedder())
    assert b.card_modes() == ()
    card = card_for_backend(b)
    assert card.modes == [] and card.env_gap == "not initialized"


def test_shutdown_closes_store_and_reports(tmp_path, embedder):
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V5", hermes_home=str(tmp_path / "home"))
    b.add_source("note:z", text="Shutdown relay text.")
    b.shutdown()
    assert b.card_modes() == ()
    assert b._store is None
    with pytest.raises(RuntimeError):
        b.add_source("note:z", text="Shutdown relay text.")
    with pytest.raises(RuntimeError):
        b.search("Shutdown", "vec", 8)


def test_dimension_mismatch_degrades_honestly(tmp_path, embedder):
    home = tmp_path / "home"
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V6", hermes_home=str(home))
    b.add_source("note:dim", text="Dimension probe source.")
    b.shutdown()
    other = VecBackend(embedder=lambda texts: [[0.5] * 4 for _ in texts])
    other.initialize(session_id="V6", hermes_home=str(home))
    try:
        assert other.card_modes() == ()
        assert "dimension mismatch" in other._vec_gap
    finally:
        other.shutdown()


def test_store_is_0600_and_reopened(tmp_path, embedder):
    home = tmp_path / "home"
    first = VecBackend(embedder=embedder)
    first.initialize(session_id="V7", hermes_home=str(home))
    first.add_source("note:persist", text="Persisted relay text.")
    first.shutdown()
    assert (first.db_path.stat().st_mode & 0o777) == 0o600
    second = VecBackend(embedder=FakeEmbedder())
    second.initialize(session_id="V7", hermes_home=str(home))
    try:
        assert second.ingest_status("note:persist")["chunks_total"] == 1
        assert second.search("Persisted", "vec", 8)[0]["source_ref"] == "note:persist"
    finally:
        second.shutdown()


# ── path ingest + sidecar context ─────────────────────────────────────────────


def _docs_root(tmp_path):
    root = tmp_path / "docs"
    root.mkdir(exist_ok=True)
    return root


def _write_doc(root, name, text="Document body about relays.", sidecar=None):
    doc = root / name
    doc.write_text(text, encoding="utf-8")
    if sidecar is not None:
        (root / (doc.stem + "-kontext.md")).write_text(sidecar, encoding="utf-8")
    return doc


def test_path_ingest_reads_the_file(tmp_path, embedder):
    root = _docs_root(tmp_path)
    doc = _write_doc(root, "relay.md", "File body about the relay tower.")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        out = b.add_source("file:relay.md", path=str(doc))
        assert out["status"] == "ingested"
        hit = b.search("tower", "vec", 8)[0]
        assert hit["source_ref"] == "file:relay.md"
        assert hit["content"] == "File body about the relay tower."
    finally:
        b.shutdown()


def test_path_ingest_applies_sidecar_header_to_every_chunk(tmp_path, embedder):
    root = _docs_root(tmp_path)
    sidecar = (
        "---\ntitle: kontext-case\ntype: source\n---\n\n"
        "# Ruling of the regional court, case 26 O 9884/25\n\n"
        "**Verfahren.** Regional court, 26th chamber, case 26 O 9884/25.\n"
    )
    doc = _write_doc(root, "ruling.md", "Body of the ruling without the name.",
                     sidecar=sidecar)
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        out = b.add_source("file:ruling.md", path=str(doc))
        rows = b._store.execute(
            "SELECT content FROM vecchunks WHERE source_ref = ?",
            ("file:ruling.md",)).fetchall()
        assert len(rows) == out["chunks_total"]
        for (content,) in rows:
            assert content.startswith("[Ruling of the regional court")
            assert "26 O 9884/25" in content
    finally:
        b.shutdown()


def test_text_ingest_never_reads_a_sidecar(tmp_path, embedder):
    root = _docs_root(tmp_path)
    _write_doc(root, "ruling.md", "Body text.", sidecar="# Sidecar Heading\n\nkey line\n")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        b.add_source("note:text-only", text="Body text.")
        rows = b._store.execute(
            "SELECT content FROM vecchunks WHERE source_ref = 'note:text-only'").fetchall()
        assert rows[0][0] == "Body text."
    finally:
        b.shutdown()


def test_path_ingest_refuses_outside_roots(tmp_path, embedder):
    root = _docs_root(tmp_path)
    outside = tmp_path / "elsewhere"
    outside.mkdir()
    doc = _write_doc(outside, "leak.md")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        with pytest.raises(PermissionError, match="outside the configured ingest roots"):
            b.add_source("file:leak.md", path=str(doc))
    finally:
        b.shutdown()


def test_path_ingest_refuses_hermes_home(tmp_path, embedder):
    home = tmp_path / "home"
    home.mkdir()
    doc = _write_doc(home, "secret.md")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(home),
                 provider_config={"vec_ingest_roots": str(tmp_path)})
    try:
        with pytest.raises(PermissionError, match="HERMES_HOME"):
            b.add_source("file:secret.md", path=str(doc))
    finally:
        b.shutdown()


def test_path_ingest_refuses_dot_env_names(tmp_path, embedder):
    root = _docs_root(tmp_path)
    doc = _write_doc(root, ".env.local")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        with pytest.raises(PermissionError, match=r"\.env"):
            b.add_source("file:env", path=str(doc))
    finally:
        b.shutdown()


def test_path_ingest_refuses_ssh_dir(tmp_path, embedder, monkeypatch):
    home = tmp_path / "fake-home"
    home.mkdir()
    monkeypatch.setattr(vec_module.Path, "home", staticmethod(lambda: home))
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "hermes-home"),
                 provider_config={"vec_ingest_roots": str(tmp_path)})
    try:
        with pytest.raises(PermissionError, match=r"\.ssh"):
            b.add_source("file:key", path=str(home / ".ssh" / "id_rsa"))
    finally:
        b.shutdown()


def test_path_ingest_refuses_symlink_escape(tmp_path, embedder):
    root = _docs_root(tmp_path)
    outside = tmp_path / "outside"
    outside.mkdir()
    secret = _write_doc(outside, "secret.md")
    link = root / "innocent.md"
    link.symlink_to(secret)
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        with pytest.raises(PermissionError):
            b.add_source("file:link", path=str(link))
    finally:
        b.shutdown()


def test_path_ingest_missing_file_raises(tmp_path, embedder):
    root = _docs_root(tmp_path)
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        with pytest.raises(FileNotFoundError):
            b.add_source("file:missing.md", path=str(root / "missing.md"))
    finally:
        b.shutdown()


def test_pdf_path_ingest_fails_loud(tmp_path, embedder):
    root = _docs_root(tmp_path)
    doc = root / "ruling.pdf"
    doc.write_bytes(b"%PDF-1.4 not really a pdf")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": str(root)})
    try:
        with pytest.raises(RuntimeError, match="pdf ingest is not wired"):
            b.add_source("file:ruling.pdf", path=str(doc), pages=2)
        assert b.ingest_status("file:ruling.pdf") is None
    finally:
        b.shutdown()


def test_wiki_root_counts_as_ingest_root(tmp_path, embedder):
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    doc = _write_doc(wiki, "page.md", "Wiki page body about relays.")
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"wiki_root": str(wiki)})
    try:
        assert [r.name for r in b._ingest_roots()] == ["wiki"]
        out = b.add_source("wiki:page.md", path=str(doc))
        assert out["status"] == "ingested"
    finally:
        b.shutdown()


def test_ingest_roots_accept_comma_string(tmp_path, embedder):
    docs = tmp_path / "docs"
    docs.mkdir()
    wiki = tmp_path / "wiki"
    wiki.mkdir()
    b = VecBackend(embedder=embedder)
    b.initialize(session_id="V8", hermes_home=str(tmp_path / "home"),
                 provider_config={"vec_ingest_roots": f"{docs},{wiki}"})
    try:
        assert [r.name for r in b._ingest_roots()] == ["docs", "wiki"]
    finally:
        b.shutdown()


# ── sidecar helper ────────────────────────────────────────────────────────────


def test_sidecar_yields_heading_and_key_line(tmp_path):
    doc = tmp_path / "26-o-9884-25-redacted.pdf"
    doc.write_text("x", encoding="utf-8")
    (tmp_path / "26-o-9884-25-redacted-kontext.md").write_text(
        "---\ntitle: kontext-26-o-9884-25-redacted\ntype: source\n---\n\n"
        "# Ruling of the regional court, case 26 O 9884/25\n\n"
        "**Verfahren.** Regional court, 26th chamber, case 26 O 9884/25.\n\n"
        "rest of the text\n",
        encoding="utf-8",
    )
    header = _sidecar_context(str(doc), "wiki:sources/x.pdf")
    assert header.startswith("Ruling of the regional court")
    assert "26 O 9884/25" in header
    assert "kontext-26-o-9884-25" not in header  # the heading wins over the title


def test_sidecar_without_heading_falls_back_to_title(tmp_path):
    doc = tmp_path / "report.md"
    doc.write_text("x", encoding="utf-8")
    (tmp_path / "report-kontext.md").write_text(
        "---\ntitle: ILO Global Employment Trends Youth 2026\ntype: source\n---\n\n"
        "no heading, plain text\n",
        encoding="utf-8",
    )
    header = _sidecar_context(str(doc), "wiki:sources/report.md")
    assert header.startswith("ILO Global Employment Trends")


def test_sidecar_absent_is_empty(tmp_path):
    doc = tmp_path / "plain.md"
    doc.write_text("x", encoding="utf-8")
    assert _sidecar_context(str(doc), "wiki:sources/plain.md") == ""


def test_sidecar_fails_soft_on_unreadable_sidecar(tmp_path):
    doc = tmp_path / "doc.md"
    doc.write_text("x", encoding="utf-8")
    (tmp_path / "doc-kontext.md").mkdir()  # a directory, not a file
    assert _sidecar_context(str(doc), "r") == ""


def test_sidecar_key_line_is_capped(tmp_path):
    doc = tmp_path / "case.md"
    doc.write_text("x", encoding="utf-8")
    (tmp_path / "case-kontext.md").write_text(
        "---\ntitle: t\n---\n\n# Case\n\n**Verfahren.** " + ("Az." * 200) + "\n",
        encoding="utf-8",
    )
    header = _sidecar_context(str(doc), "wiki:sources/case.md")
    assert 0 < len(header) <= 280


def test_sidecar_refuses_odd_inputs():
    assert _sidecar_context("", "ref") == ""
    assert _sidecar_context(None, "ref") == ""


# ── conformance ───────────────────────────────────────────────────────────────


def test_conformance_passes_with_an_available_embedder(embedder):
    assert_conformant(VecBackend(embedder=embedder))
