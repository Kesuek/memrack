"""tests/core/kernel/test_contracts.py — contract tests for memrack_core.kernel.contracts.

Wire semantics follow design §15 (F7 KORRIGIERT): to_dict()/as_dict() write ALL declared
fields in *_FIELDS order, None as null. (The §12 parentheticals predate that correction;
the frozen test NAMES from §12 are kept verbatim.)
"""

import pytest

from memrack_core.kernel.contracts import (
    ANSWER_FIELDS,
    CARD_FIELDS,
    DEFAULT_LIMIT,
    HIT_FIELDS,
    INGEST_JOB_FIELDS,
    INGEST_STATES,
    MAX_LIMIT,
    MIN_LIMIT,
    MODE_ALL,
    SCOPE_FIELDS,
    Card,
    ContractError,
    Hit,
    IngestJob,
    ScopeKey,
    SearchAnswer,
    SearchRequest,
    estimate_tokens,
    hit_key,
    hit_tokens,
    jaccard,
    query_tokens,
    union_modes,
    utc_now_iso,
    valid_ts,
)


# --- ScopeKey -----------------------------------------------------------------


def test_scope_key_defaults_and_key():
    sk = ScopeKey()
    assert sk.key() == "default|hermes||"
    d = sk.as_dict()
    assert set(d) == set(SCOPE_FIELDS)
    assert len(d) == 4
    assert d["profile"] == "default"
    assert d["client"] == "hermes"
    assert d["session"] == ""
    assert d["agent"] == ""


def test_scope_key_rejects_bad_profile_and_client():
    for bad in ("", "Admin", "a/b", "has space"):
        with pytest.raises(ContractError):
            ScopeKey(profile=bad)
        with pytest.raises(ContractError):
            ScopeKey(client=bad)


def test_scope_key_session_and_agent_optional():
    sk = ScopeKey(session="", agent="")
    assert sk.session == "" and sk.agent == ""
    with pytest.raises(ContractError):
        ScopeKey(session="s" * 129)  # max 128


def test_scope_key_from_dict_ignores_extra_keys():
    sk = ScopeKey.from_dict({"profile": "p", "client": "c", "session": "s", "extra": 1})
    assert sk.profile == "p"
    assert sk.client == "c"
    assert sk.session == "s"
    assert not hasattr(sk, "extra")


# --- SearchRequest ------------------------------------------------------------


def test_search_request_defaults():
    r = SearchRequest(query="x")
    assert r.mode == MODE_ALL == "all"
    assert r.backend is None
    assert r.limit == DEFAULT_LIMIT == 8
    assert isinstance(r.scope, ScopeKey)
    assert r.scope.key() == "default|hermes||"


def test_search_request_limit_clamped():
    assert SearchRequest(query="q", limit=0).limit == MIN_LIMIT == 1
    assert SearchRequest(query="q", limit=99).limit == MAX_LIMIT == 32
    assert SearchRequest(query="q", limit="5").limit == 5


def test_search_request_rejects_bad_limit_type_and_mode():
    with pytest.raises(ContractError):
        SearchRequest(query="q", limit="x")
    with pytest.raises(ContractError):
        SearchRequest(query="q", mode="ALL")


def test_search_request_backend_validation():
    assert SearchRequest(query="q", backend="base-db").backend == "base-db"
    with pytest.raises(ContractError):
        SearchRequest(query="q", backend="../x")


def test_search_request_cache_scope_shape():
    r = SearchRequest(query="  Relay   PORT  ", limit=4)
    cs = r.cache_scope(backends=["base-db"], modes=["vec", "fts"], rack_wide=True)
    assert set(cs) == {"query", "modes", "backends", "limit", "rack_wide"}
    assert cs["query"] == "port relay"  # lowercased, sorted, whitespace-collapsed
    assert cs["modes"] == ["fts", "vec"]  # sorted
    assert cs["backends"] == ["base-db"]
    assert cs["limit"] == 4
    assert cs["rack_wide"] is True


# --- Hit ----------------------------------------------------------------------


def test_hit_wire_keys_golden():
    hit = Hit(
        backend="vec", kind="doc", id=12, content="c", target="vec:sources/x.md#c1",
        snippet="s", chunk_id=12, source_ref="sources/x.md", ref="vec:sources/x.md#c1",
        rank=1, distance=0.91, ts="2026-11-06T01:25:16.123456Z", hits=2,
        score=0.016393, found_by=["fts", "vec"], mode="vec", cached=False,
    )
    d = hit.to_dict()
    assert list(d) == list(HIT_FIELDS)  # exact wire order
    assert d["backend"] == "vec"
    assert d["score"] == 0.016393
    assert d["found_by"] == ["fts", "vec"]


def test_hit_omits_none_fields_and_keeps_zero_values():
    # design §15 (F7 KORRIGIERT): None-Felder werden als null geschrieben (nicht weggelassen);
    # Nicht-None-Defaults (0, 0.0, []) stehen immer im Wire.
    hit = Hit(backend="base-db", kind="fact")
    d = hit.to_dict()
    assert list(d) == list(HIT_FIELDS)
    assert d["hits"] == 0
    assert d["score"] == 0.0
    assert d["found_by"] == []
    assert d["snippet"] is None  # Präsenz als null, keine Feld-Weglassung


def test_hit_roundtrip_from_dict_tolerant():
    d = {"backend": "vec", "kind": "doc", "id": 5, "unknown_key": 123}
    hit = Hit.from_dict(d)
    assert hit.backend == "vec"
    assert hit.id == 5
    assert not hasattr(hit, "unknown_key")


def test_hit_key_target_and_content_fallback():
    h_target = Hit(backend="a", target="t1")
    assert hit_key(h_target) == "a:t1"
    assert h_target.key() == hit_key(h_target)
    h_content = Hit(backend="a", content="x")
    assert hit_key(h_content) == "a:content:x"
    h_other = Hit(backend="b", content="x")
    assert hit_key(h_other) == "b:content:x"
    assert hit_key(h_content) != hit_key(h_other)  # backend-anchored, kein Kollaps


# --- Card ---------------------------------------------------------------------


def test_card_wire_keys_and_optional_slots():
    card = Card(name="base-db", best_for="facts", modes=["fts"], write=True,
                search=True, built_in=True)
    d = card.as_dict()
    assert list(d) == list(CARD_FIELDS)
    assert d["env_gap"] is None  # §15: Präsenz als null
    card2 = Card(name="x", draft=True)
    assert card2.as_dict()["draft"] is True


def test_card_from_dict_roundtrip_and_declared():
    card = Card(name="vec", declared=["pointers"], env_gap="no embedder")
    back = Card.from_dict(card.as_dict())
    assert back.name == "vec"
    assert back.declared == ["pointers"]
    assert back.env_gap == "no embedder"
    # tolerante from_dict: unbekannte Keys ignoriert
    assert Card.from_dict({"name": "y", "bogus": 1}).name == "y"


# --- SearchAnswer -------------------------------------------------------------


def test_search_answer_ok_shape():
    ans = SearchAnswer(
        query="Relay Port",
        results=[Hit(backend="base-db")],
        rack_status={"base-db": {"modes": ["fts"], "participation": "searched"}},
    )
    assert ans.ok is True
    d = ans.as_dict()
    assert list(d) == list(ANSWER_FIELDS)
    assert d["cached"] is False  # Nicht-None-Default emittiert
    assert d["engine_errors"] == []
    assert d["rack_status"] == {"base-db": {"modes": ["fts"], "participation": "searched"}}
    assert isinstance(d["results"], list) and d["results"][0]["backend"] == "base-db"


def test_search_answer_error_shape():
    ans = SearchAnswer(
        error="unknown mode 'foo'",
        error_kind="unknown_mode",
        hint="modes: all|fts|vec|pointers",
        rack_status={"base-db": {"modes": ["fts"], "participation": "searched"}},
    )
    assert ans.ok is False
    d = ans.as_dict()
    assert d["error"] == "unknown mode 'foo'"
    assert d["error_kind"] == "unknown_mode"
    assert d["hint"] == "modes: all|fts|vec|pointers"
    assert "rack_status" in d  # rack_status immer, auch auf Fehlerantworten


def test_search_answer_cached_slot():
    scope = {"query": "x", "modes": ["fts"], "backends": ["base-db"], "limit": 8, "rack_wide": True}
    ans = SearchAnswer(cached=True, cache_scope=scope,
                       buffer={"matched": 1, "similarity": 0.5, "note": ""})
    d = ans.as_dict()
    assert d["cached"] is True
    assert d["cache_scope"] == scope
    assert d["buffer"] == {"matched": 1, "similarity": 0.5, "note": ""}


def test_search_answer_from_dict_tolerant():
    ans = SearchAnswer.from_dict({
        "query": "q", "mode": "all", "unknown": 1,
        "results": [{"backend": "vec", "kind": "doc"}],
    })
    assert ans.query == "q"
    assert len(ans.results) == 1
    assert ans.results[0].backend == "vec"


# --- IngestJob ----------------------------------------------------------------


def test_ingest_job_states_and_terminal():
    assert INGEST_STATES == ("queued", "running", "done", "failed")
    assert IngestJob(state="done").terminal is True
    assert IngestJob(state="failed").terminal is True
    assert IngestJob(state="queued").terminal is False
    with pytest.raises(ContractError):
        IngestJob(state="bogus")


def test_ingest_job_progress_and_dict():
    job = IngestJob(source_ref="s", chunks_total=4, chunks_done=1)
    assert job.progress() == 0.25
    assert IngestJob(chunks_total=0).progress() == 0.0
    with pytest.raises(ContractError):
        IngestJob(source_ref="s", chunks_total=2, chunks_done=3)
    d = job.to_dict()
    assert list(d) == list(INGEST_JOB_FIELDS)


# --- Helfer -------------------------------------------------------------------


def test_estimate_tokens_formula():
    assert estimate_tokens("") == 1
    assert estimate_tokens("abcd") == 1
    assert estimate_tokens("abcde") == 2
    assert estimate_tokens("x" * 4000) == 1000


def test_hit_tokens_prefers_snippet():
    h1 = Hit(backend="v", content="a" * 40, snippet="abcdefgh")
    assert hit_tokens(h1) == estimate_tokens("abcdefgh") == 2
    assert hit_tokens(h1) != estimate_tokens("a" * 40)  # snippet wins, nicht content
    h2 = Hit(backend="v", content="a" * 40)
    assert hit_tokens(h2) == estimate_tokens("a" * 40) == 10


def test_query_tokens_and_jaccard():
    assert query_tokens("Relay Port a") == frozenset({"relay", "port"})  # len>1, lower
    assert query_tokens("") == frozenset()
    assert jaccard(frozenset(), frozenset({"a"})) == 0.0
    assert jaccard(frozenset({"a"}), frozenset()) == 0.0
    assert jaccard(frozenset({"a", "b"}), frozenset({"b", "c"})) == pytest.approx(1 / 3)


def test_union_modes_sorted_and_deduped():
    cards = {
        "z": Card(name="z", modes=["m2", "m1"]),
        "a": Card(name="a", modes=["m1", "m3"]),
    }
    # Iteration über sorted(names): a zuerst (m1, m3), dann z (m2, m1->dup) => first-seen
    assert union_modes(cards) == ["m1", "m3", "m2"]
    assert union_modes(cards, names=["z", "a"]) == ["m1", "m3", "m2"]  # names werden sortiert (§2.9)
    # Dict-Werte (Mappings) werden ebenso toleriert wie Card-Objekte
    assert union_modes({"a": {"name": "a", "modes": ["x", "y"]}}) == ["x", "y"]
    # Card.capability_union == union_modes
    assert Card.capability_union(cards) == union_modes(cards)


def test_valid_ts_and_utc_now_iso():
    ts = utc_now_iso()
    assert valid_ts(ts) is True
    assert valid_ts("2026-01-01T00:00:00Z") is False  # keine Mikrosekunden
    assert valid_ts("2026-01-01T00:00:00.123456Z") is True
    assert valid_ts("") is False


# --- review r1 regressions ----------------------------------------------------


def test_scope_key_from_dict_rejects_explicit_invalid_values():
    assert ScopeKey.from_dict({}).key() == "default|hermes||"
    assert ScopeKey.from_dict({"profile": "p"}).profile == "p"
    for bad in (
        {"profile": None},
        {"client": None},
        {"profile": ""},
        {"session": None},
        {"agent": None},
    ):
        with pytest.raises(ContractError):
            ScopeKey.from_dict(bad)


def test_search_request_from_dict_rejects_explicit_invalid_values():
    assert SearchRequest.from_dict({"query": "q"}).mode == MODE_ALL
    bad = {"query": "q", "mode": "", "backend": "", "scope": 3, "limit": None}
    with pytest.raises(ContractError):
        SearchRequest.from_dict(bad)
    for payload in (
        {"query": "q", "mode": ""},
        {"query": "q", "backend": ""},
        {"query": "q", "scope": 3},
        {"query": "q", "limit": None},
        {"query": "q", "scope": {"profile": None}},
    ):
        with pytest.raises(ContractError):
            SearchRequest.from_dict(payload)


def test_search_request_limit_overflow_and_query_zero_normalized():
    with pytest.raises(ContractError):
        SearchRequest(query="q", limit=float("inf"))
    with pytest.raises(ContractError):
        SearchRequest(query="q", limit=float("nan"))
    assert SearchRequest(0).query == ""
    assert SearchRequest(None).query == ""


def test_scope_key_rejects_c1_control_chars():
    with pytest.raises(ContractError):
        ScopeKey(session="a\x85b")
    with pytest.raises(ContractError):
        ScopeKey(session="a\x9fb")

def test_scope_key_rejects_control_chars_at_edges_before_strip():
    with pytest.raises(ContractError):
        ScopeKey(session="\x85tenant")
    with pytest.raises(ContractError):
        ScopeKey(session="tenant\x85")
    with pytest.raises(ContractError):
        ScopeKey(profile="tenant\t")
