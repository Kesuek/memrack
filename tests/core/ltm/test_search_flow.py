"""tests/core/ltm/test_search_flow.py — explicit search contract (L6)."""

import time

import pytest

from memrack_core.kernel.contracts import (
    ANSWER_FIELDS,
    HIT_FIELDS,
    Card,
    SearchRequest,
)
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.search_flow import cache_scope, explicit_search, rack_status_slot


class FakeBackend:
    """Duck backend: cards from card_modes(), deterministic canned hits."""

    def __init__(
        self,
        name,
        modes=("fts",),
        *,
        hits=None,
        error=None,
        error_obj=None,
        delay=0.0,
        touch_error=None,
        calls=None,
        touched=None,
    ):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}
        self._error = error
        self._error_obj = error_obj or RuntimeError("boom")
        self._delay = delay
        self._touch_error = touch_error
        self.calls = calls if calls is not None else []
        self.touched = touched if touched is not None else []

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k, session_id=""):
        self.calls.append((self.name, mode, query, k))
        if self._delay:
            time.sleep(self._delay)
        if self._error in (mode, "*"):
            raise self._error_obj
        hits = self._hits.get(mode, [])
        return [dict(hit) for hit in hits]

    def touch(self, ids):
        if self._touch_error is not None:
            raise self._touch_error
        self.touched.append(list(ids))


def _card(backend, modes=None, search=True):
    card = Card(
        name=backend.name,
        modes=list(backend.search_modes if modes is None else modes),
        search=search,
        built_in=True,
    )
    return card


def _cards(*backends):
    return {b.name: _card(b) for b in backends}


def _hit(backend, target, *, rank=1, mode=None, hid=1, **extra):
    hit = {
        "backend": backend,
        "kind": "fact",
        "id": hid,
        "content": f"content {target}",
        "target": target,
        "rank": rank,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }
    if mode is not None:
        hit["mode"] = mode
    hit.update(extra)
    return hit


def _req(**kwargs):
    kwargs.setdefault("query", "Relay Port")
    return SearchRequest(**kwargs)


# ── happy path + answer wire ──────────────────────────────────────────────────


def test_single_backend_fts_answer_shape():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:t1")]})
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="fts"))
    assert list(out) == list(ANSWER_FIELDS)
    assert out["error"] is None and out["error_kind"] is None
    assert out["query"] == "Relay Port"
    assert out["mode"] == "fts"
    assert out["backend"] is None
    assert out["cached"] is False
    assert out["engine_errors"] == []
    assert out["buffer"] is None
    assert out["cards"] is None
    assert out["vec_backlog"] == 0
    assert isinstance(out["ms"], int) and out["ms"] >= 0
    assert len(out["results"]) == 1
    hit = out["results"][0]
    assert hit["backend"] == "base-db"
    assert hit["mode"] == "fts"
    assert hit["found_by"] == ["fts"]
    assert be.calls == [("base-db", "fts", "Relay Port", 8)]
    assert out["hint"] is None


def test_answer_results_carry_complete_hit_wire():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:t1")]})
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="fts"))
    assert list(out["results"][0]) == list(HIT_FIELDS)


def test_mode_all_routes_union_of_modes_from_cards_only():
    db = FakeBackend(
        "base-db",
        ("fts", "pointers"),
        hits={"fts": [_hit("base-db", "db:t1", hid=1)], "pointers": []},
    )
    epi = FakeBackend("state-episodic", ("episodic",), hits={"episodic": []})
    out = explicit_search(
        {"base-db": db, "state-episodic": epi},
        _cards(db, epi),
        _req(mode="all"),
    )
    assert out["error"] is None
    assert db.calls == [
        ("base-db", "fts", "Relay Port", 8),
        ("base-db", "pointers", "Relay Port", 8),
    ]
    assert epi.calls == [("state-episodic", "episodic", "Relay Port", 8)]
    assert out["results"][0]["mode"] == "fts"
    rs = out["rack_status"]
    assert rs["base-db"]["participation"] == "searched"
    assert rs["state-episodic"]["participation"] == "searched"


def test_parallel_fanout_is_faster_than_serial():
    a = FakeBackend("a", ("fts",), delay=0.2)
    b = FakeBackend("b", ("fts",), delay=0.2)
    started = time.monotonic()
    out = explicit_search(
        {"a": a, "b": b}, _cards(a, b), _req(mode="fts"), budget_s=2.0, max_workers=2
    )
    elapsed = time.monotonic() - started
    assert out["error"] is None
    assert elapsed < 0.36, f"not parallel: {elapsed:.3f}s (serial ~0.4s)"


# ── capability routing / honest errors ───────────────────────────────────────


def test_unknown_mode_is_an_honest_error_derived_from_cards():
    be = FakeBackend("base-db", ("fts",))
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="bogus"))
    assert out["error"] == "no backend carries mode 'bogus'"
    assert out["error_kind"] == "unknown_mode"
    assert out["hint"] == "available modes: fts"
    assert out["results"] == []
    assert be.calls == []
    rs = out["rack_status"]
    assert rs["base-db"]["participation"] == "skipped"
    assert "not carried" in rs["base-db"]["reason"]


def test_mode_not_carried_by_degraded_backend_is_error_not_silent_zero():
    be = FakeBackend("base-db", ("fts",))
    # card says fts only — vec is not carried anywhere in this rack
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="vec"))
    assert out["error"] == "no backend carries mode 'vec'"
    assert out["error_kind"] == "unknown_mode"
    assert out["hint"] == "available modes: fts"
    assert out["rack_status"]


def test_unknown_backend_error_lists_registered_names():
    a = FakeBackend("wiki", ("fts",))
    b = FakeBackend("base-db", ("fts",))
    out = explicit_search(
        {"wiki": a, "base-db": b}, _cards(a, b), _req(backend="nope", mode="fts")
    )
    assert out["error"] == "unknown backend 'nope'"
    assert out["error_kind"] == "unknown_backend"
    assert out["hint"] == "registered: base-db, wiki"
    assert out["results"] == []
    assert a.calls == [] and b.calls == []
    rs = out["rack_status"]
    assert list(rs) == ["base-db", "wiki"]
    assert all(v["participation"] == "skipped" for v in rs.values())
    assert "unknown" in rs["base-db"]["reason"]


def test_backend_does_not_carry_requested_mode_error():
    db = FakeBackend("base-db", ("fts", "pointers"))
    vec = FakeBackend("vec", ("vec",))
    out = explicit_search(
        {"base-db": db, "vec": vec},
        _cards(db, vec),
        _req(backend="base-db", mode="vec"),
    )
    assert out["error"] == "backend 'base-db' does not carry mode 'vec'"
    assert out["error_kind"] == "mode_not_carried"
    assert out["hint"] == "available modes: fts, pointers"
    assert db.calls == [] and vec.calls == []
    rs = out["rack_status"]
    assert rs["base-db"]["participation"] == "skipped"
    assert "not carried" in rs["base-db"]["reason"]


def test_targeted_backend_with_no_modes_errors_on_all():
    mute = FakeBackend("mute", ())
    out = explicit_search({"mute": mute}, _cards(mute), _req(backend="mute", mode="all"))
    assert out["error"] == "backend 'mute' does not carry mode 'all'"
    assert out["error_kind"] == "mode_not_carried"
    assert out["hint"] == "available modes: none"
    assert mute.calls == []


def test_empty_query_error_with_old_hint_text():
    be = FakeBackend("base-db", ("fts",))
    req = SearchRequest(query="   ", mode="all")
    out = explicit_search({"base-db": be}, _cards(be), req)
    assert out["error"] == "query required"
    assert out["error_kind"] == "empty_query"
    assert out["hint"] == (
        "What are you looking for? One keyword is enough, e.g. 'Relay Port'"
    )
    assert be.calls == []
    rs = out["rack_status"]
    assert rs["base-db"]["participation"] == "skipped"
    assert rs["base-db"]["reason"] == "rejected: query required"


def test_empty_rack_mode_all_returns_zero_results_with_hint():
    out = explicit_search({}, {}, _req(mode="all"))
    assert out["error"] is None
    assert out["results"] == []
    assert out["hint"] == (
        "0 results. Try mode 'vec' (paraphrases) or 'pointers' (directory);"
        " broader phrasing helps too."
    )
    assert out["rack_status"] == {}
    assert out["cache_scope"] == {
        "query": "port relay",
        "modes": [],
        "backends": [],
        "limit": 8,
        "rack_wide": True,
    }


def test_mode_all_skips_backend_without_live_modes():
    db = FakeBackend("base-db", ("fts",))
    muted = FakeBackend("muted", ())
    out = explicit_search(
        {"base-db": db, "muted": muted}, _cards(db, muted), _req(mode="all")
    )
    assert out["error"] is None
    assert muted.calls == []
    rs = out["rack_status"]
    assert rs["muted"]["participation"] == "skipped"
    assert rs["muted"]["reason"] == "no live search modes"
    assert rs["base-db"]["participation"] == "searched"


def test_mode_fts_skips_backend_not_carrying_it():
    db = FakeBackend("base-db", ("fts",))
    epi = FakeBackend("state-episodic", ("episodic",))
    out = explicit_search(
        {"base-db": db, "state-episodic": epi}, _cards(db, epi), _req(mode="fts")
    )
    assert out["error"] is None
    assert epi.calls == []
    rs = out["rack_status"]
    assert rs["state-episodic"]["participation"] == "skipped"
    assert rs["state-episodic"]["reason"] == "mode 'fts' not carried"
    assert rs["base-db"]["participation"] == "searched"


# ── cache scope ───────────────────────────────────────────────────────────────


def test_cache_scope_rack_wide_all_fields():
    db = FakeBackend("base-db", ("fts", "pointers"))
    wiki = FakeBackend("wiki", ("fts",))
    req = SearchRequest(query="  Relay   Port ", limit=4)
    out = explicit_search({"base-db": db, "wiki": wiki}, _cards(db, wiki), req)
    assert out["cache_scope"] == {
        "query": "port relay",
        "modes": ["fts", "pointers"],
        "backends": ["base-db", "wiki"],
        "limit": 4,
        "rack_wide": True,
    }


def test_cache_scope_targeted_backend_is_not_rack_wide():
    db = FakeBackend("base-db", ("fts", "pointers"))
    wiki = FakeBackend("wiki", ("fts",))
    out = explicit_search(
        {"base-db": db, "wiki": wiki},
        _cards(db, wiki),
        _req(backend="base-db", mode="pointers", limit=3),
    )
    assert out["cache_scope"] == {
        "query": "port relay",
        "modes": ["pointers"],
        "backends": ["base-db"],
        "limit": 3,
        "rack_wide": False,
    }


def test_cache_scope_rack_wide_single_mode():
    db = FakeBackend("base-db", ("fts",))
    wiki = FakeBackend("wiki", ("fts", "pointers"))
    out = explicit_search(
        {"base-db": db, "wiki": wiki}, _cards(db, wiki), _req(mode="fts")
    )
    scope = out["cache_scope"]
    assert scope["modes"] == ["fts"]
    assert scope["backends"] == ["base-db", "wiki"]
    assert scope["rack_wide"] is False


def test_cache_scope_helper_normalizes_and_sorts():
    req = SearchRequest(query="  Relay   Port ", limit=5)
    scope = cache_scope(req, ["wiki", "base-db"], ["vec", "fts"], True)
    assert scope == {
        "query": "port relay",
        "modes": ["fts", "vec"],
        "backends": ["base-db", "wiki"],
        "limit": 5,
        "rack_wide": True,
    }


def test_error_answers_leave_cache_scope_empty():
    be = FakeBackend("base-db", ("fts",))
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="bogus"))
    assert out["cache_scope"] is None


# ── engine errors, backlog, touch ─────────────────────────────────────────────


def test_engine_error_is_isolated_and_reported():
    broken = FakeBackend("broken", ("fts",), error="*")
    healthy = FakeBackend("healthy", ("fts",), hits={"fts": [_hit("healthy", "h:1")]})
    out = explicit_search(
        {"broken": broken, "healthy": healthy},
        _cards(broken, healthy),
        _req(mode="fts"),
    )
    assert out["error"] is None
    assert [h["backend"] for h in out["results"]] == ["healthy"]
    assert out["engine_errors"] == [
        {"backend": "broken", "mode": "fts", "error": "RuntimeError: boom"}
    ]
    assert set(out["engine_errors"][0]) == {"backend", "mode", "error"}
    rs = out["rack_status"]
    assert rs["broken"]["participation"] == "gap"
    assert rs["healthy"]["participation"] == "searched"


def test_bad_rank_from_backend_yields_normal_results_not_a_crash():
    db = FakeBackend(
        "base-db",
        ("fts",),
        hits={"fts": [_hit("base-db", "b:t1", rank="abc")]},
    )
    out = explicit_search({"base-db": db}, _cards(db), _req(mode="fts"))
    assert out["error"] is None
    assert out["error_kind"] is None
    assert out["engine_errors"] == []
    assert len(out["results"]) == 1
    hit = out["results"][0]
    assert hit["target"] == "b:t1"
    assert hit["rank"] == 1
    assert hit["score"] == pytest.approx(1.0 / 159.0)


def test_bad_rank_backend_still_ranks_below_healthy_rank_one():
    broken = FakeBackend(
        "broken", ("fts",), hits={"fts": [_hit("broken", "x:1", rank="abc")]}
    )
    healthy = FakeBackend(
        "healthy", ("fts",), hits={"fts": [_hit("healthy", "h:1", rank=1)]}
    )
    out = explicit_search(
        {"broken": broken, "healthy": healthy},
        _cards(broken, healthy),
        _req(mode="fts"),
    )
    assert out["error"] is None
    assert [h["backend"] for h in out["results"]] == ["healthy", "broken"]
    assert out["results"][1]["score"] == pytest.approx(1.0 / 159.0)


def test_mixed_error_only_failed_mode_lands_in_engine_errors():
    flaky = FakeBackend(
        "flaky",
        ("fts", "vec"),
        hits={"vec": [_hit("flaky", "f:1", mode="vec")]},
        error="fts",
    )
    out = explicit_search({"flaky": flaky}, _cards(flaky), _req(mode="all"))
    assert out["engine_errors"] == [
        {"backend": "flaky", "mode": "fts", "error": "RuntimeError: boom"}
    ]
    assert len(out["results"]) == 1
    assert out["results"][0]["mode"] == "vec"


def test_engine_errors_are_deterministic_in_job_order():
    a = FakeBackend("a", ("fts",), error="*", error_obj=ValueError("first"))
    b = FakeBackend("b", ("fts",), error="*", error_obj=KeyError("second"))
    out = explicit_search({"b": b, "a": a}, _cards(a, b), _req(mode="fts"))
    assert [e["backend"] for e in out["engine_errors"]] == ["a", "b"]
    assert out["engine_errors"][0]["error"] == "ValueError: first"
    assert out["engine_errors"][1]["error"].startswith("KeyError")


def test_backlog_timeout_is_an_engine_error_with_partial_results():
    slow = FakeBackend("slow", ("fts",), delay=0.5)
    fast = FakeBackend("fast", ("fts",), hits={"fts": [_hit("fast", "f:1")]})
    out = explicit_search(
        {"slow": slow, "fast": fast},
        _cards(slow, fast),
        _req(mode="fts"),
        budget_s=0.05,
        max_workers=2,
    )
    assert out["error"] is None
    assert [h["backend"] for h in out["results"]] == ["fast"]
    assert len(out["engine_errors"]) == 1
    err = out["engine_errors"][0]
    assert err["backend"] == "slow" and err["mode"] == "fts"
    assert "TimeoutError" in err["error"]
    assert out["rack_status"]["slow"]["participation"] == "gap"


def test_vec_backlog_surfaces_and_is_stripped_from_hits():
    vec = FakeBackend(
        "vec",
        ("vec",),
        hits={
            "vec": [
                _hit("vec", "v:1", hid=11, _vec_backlog=2),
                _hit("vec", "v:2", hid=12, rank=2, _vec_backlog=5),
            ]
        },
    )
    out = explicit_search({"vec": vec}, _cards(vec), _req(mode="vec"))
    assert out["vec_backlog"] == 5
    assert all("_vec_backlog" not in h for h in out["results"])


def test_zero_results_hint_rack_wide():
    be = FakeBackend("base-db", ("fts",))
    out = explicit_search({"base-db": be}, _cards(be), _req(mode="fts"))
    assert out["results"] == []
    assert out["engine_errors"] == []
    assert out["hint"] == (
        "0 results. Try mode 'vec' (paraphrases) or 'pointers' (directory);"
        " broader phrasing helps too."
    )


def test_zero_results_hint_names_targeted_backend():
    be = FakeBackend("base-db", ("fts",))
    out = explicit_search(
        {"base-db": be}, _cards(be), _req(backend="base-db", mode="fts")
    )
    assert out["hint"] == (
        "0 results. Only 'base-db' was searched — try backend=None for the whole"
        " rack. Try mode 'vec' (paraphrases) or 'pointers' (directory);"
        " broader phrasing helps too."
    )


def test_no_hint_when_engine_errors_present():
    broken = FakeBackend("broken", ("fts",), error="*")
    out = explicit_search({"broken": broken}, _cards(broken), _req(mode="fts"))
    assert out["results"] == []
    assert out["engine_errors"]
    assert out["hint"] is None


def test_touch_true_touches_int_ids_per_backend():
    db = FakeBackend(
        "base-db",
        ("fts",),
        hits={
            "fts": [
                _hit("base-db", "db:t1", hid=7, rank=1),
                _hit("base-db", "db:t2", hid="abc", rank=2),
                _hit("base-db", "db:t3", hid=9, rank=3),
            ]
        },
    )
    out = explicit_search({"base-db": db}, _cards(db), _req(mode="fts"), touch=True)
    assert out["error"] is None
    assert db.touched == [[7, 9]]


def test_touch_false_does_not_touch():
    db = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "db:t1", hid=7)]})
    out = explicit_search({"base-db": db}, _cards(db), _req(mode="fts"), touch=False)
    assert out["error"] is None
    assert db.touched == []


def test_touch_is_not_called_when_backend_has_no_hits():
    db = FakeBackend("base-db", ("fts",))
    explicit_search({"base-db": db}, _cards(db), _req(mode="fts"), touch=True)
    assert db.touched == []


def test_touch_error_is_isolated_from_the_answer():
    db = FakeBackend(
        "base-db",
        ("fts",),
        hits={"fts": [_hit("base-db", "db:t1", hid=7)]},
        touch_error=RuntimeError("touch exploded"),
    )
    out = explicit_search({"base-db": db}, _cards(db), _req(mode="fts"), touch=True)
    assert out["error"] is None
    assert out["engine_errors"] == []
    assert len(out["results"]) == 1


def test_touch_groups_int_ids_per_backend_in_merged_order():
    a = FakeBackend(
        "a",
        ("fts",),
        hits={
            "fts": [
                _hit("a", "a:1", hid=10, rank=1),
                _hit("a", "a:2", hid=11, rank=2),
            ]
        },
    )
    b = FakeBackend("b", ("fts",), hits={"fts": [_hit("b", "b:1", hid=20, rank=1)]})
    explicit_search({"a": a, "b": b}, _cards(a, b), _req(mode="fts"), touch=True)
    assert a.touched == [[10, 11]]
    assert b.touched == [[20]]


def test_backend_without_touch_method_is_skipped_quietly():
    class SearchOnly:
        name = "search-only"
        search_modes = ("fts",)

        def card_modes(self):
            return ("fts",)

        def search(self, query, mode, k, session_id=""):
            return [_hit("search-only", "s:1", hid=3)]

    be = SearchOnly()
    out = explicit_search({"search-only": be}, _cards(be), _req(mode="fts"), touch=True)
    assert out["error"] is None
    assert len(out["results"]) == 1


# ── cards as objects vs dicts, request tolerance ─────────────────────────────


def test_cards_accept_card_objects_and_dicts():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:1")]})
    card = card_for_backend(be)
    assert isinstance(card, Card)
    out_obj = explicit_search({"base-db": be}, {"base-db": card}, _req(mode="fts"))
    out_dict = explicit_search(
        {"base-db": be}, {"base-db": {"name": "base-db", "modes": ["fts"]}}, _req(mode="fts")
    )
    assert out_obj["error"] is None and out_dict["error"] is None
    assert out_obj["rack_status"]["base-db"]["modes"] == ["fts"]
    assert out_dict["rack_status"]["base-db"]["modes"] == ["fts"]


def test_request_mapping_is_coerced_to_search_request():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:1")]})
    out = explicit_search(
        {"base-db": be}, _cards(be), {"query": "Relay Port", "mode": "fts", "limit": 2}
    )
    assert out["error"] is None
    assert out["query"] == "Relay Port"
    assert be.calls == [("base-db", "fts", "Relay Port", 2)]


def test_invalid_request_type_raises():
    with pytest.raises(TypeError):
        explicit_search({}, {}, "not a request")


# ── rack_status_slot helper ──────────────────────────────────────────────────


def test_rack_status_slot_participation_states():
    cards = {"a": Card(name="a", modes=["fts"]), "b": Card(name="b", modes=["vec"]),
             "c": Card(name="c", modes=["fts"])}
    slot = rack_status_slot(
        cards,
        ran={"a": ["fts"]},
        skipped={"b": "mode 'fts' not carried"},
        engine_errors=[{"backend": "c", "mode": "fts", "error": "boom"}],
    )
    assert list(slot) == ["a", "b", "c"]
    assert slot["a"] == {"modes": ["fts"], "participation": "searched"}
    assert slot["b"] == {
        "modes": ["vec"],
        "participation": "skipped",
        "reason": "mode 'fts' not carried",
    }
    assert slot["c"] == {"modes": ["fts"], "participation": "gap"}


def test_rack_status_slot_string_skip_marks_whole_rack():
    cards = {"a": Card(name="a", modes=["fts"]), "b": Card(name="b", modes=["fts"])}
    slot = rack_status_slot(cards, skipped="rejected: query required")
    assert slot["a"]["participation"] == "skipped"
    assert slot["a"]["reason"] == "rejected: query required"
    assert slot["b"]["reason"] == "rejected: query required"


def test_rack_status_slot_reason_overrides_skipped_map():
    cards = {"a": Card(name="a", modes=["fts"])}
    slot = rack_status_slot(cards, skipped={"a": "mode not carried"}, reason="only 'x'")
    assert slot["a"]["reason"] == "only 'x'"
