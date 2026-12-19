"""Prototype tests for memrack_core (dev stage M1).

Pin the properties the prototype claims:
  * LTM: capability routing from cards (no hardcoded mode list), parallel
    fan-out with budget/error isolation, RRF semantics unchanged;
  * WM: pinboard decay/refresh/no-echo-chamber AND the scope-aware cache gate
    (T-056): a fts-seeded pin never answers a rack-wide search, serving honours
    the caller's limit;
  * selection: deterministic order, hysteresis, token budget with reasons;
  * import law: memrack_core imports nothing from Hermes.
"""

from __future__ import annotations

import pathlib
import sys
import time

import pytest

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from memrack_core.contracts import ScopeKey, SearchRequest, union_modes
from memrack_core.ltm.executor import fan_out
from memrack_core.ltm.rrf import rrf_merge
from memrack_core.ltm.search_flow import explicit_search
from memrack_core.wm.pinboard import MAX_SCORE, MIN_SERVE_SCORE, Pinboard
from memrack_core.wm.selection import SelectionPolicy, Selector

CORE_DIR = pathlib.Path(__file__).resolve().parent.parent / "memrack_core"


# ── fakes ────────────────────────────────────────────────────────────────────

class FakeBackend:
    def __init__(self, name, modes, hits_by_mode, *, delay=0.0, boom_mode=None):
        self.name = name
        self.modes = tuple(modes)
        self.hits_by_mode = hits_by_mode
        self.delay = delay
        self.boom_mode = boom_mode
        self.touched: list[list[int]] = []

    def search(self, query, mode, limit):
        if self.delay:
            time.sleep(self.delay)
        if mode == self.boom_mode:
            raise RuntimeError("backend %s exploded in %s" % (self.name, mode))
        return [dict(h) for h in (self.hits_by_mode.get(mode) or [])][:limit]

    def touch(self, ids):
        self.touched.append(list(ids))

    def card(self):
        return {"modes": list(self.modes)}


def make_rack(*backends):
    return ({b.name: b for b in backends},
            {b.name: b.card() for b in backends})


def hit(backend, target, *, rank=1, content="text", kind="fact", id_=1, ts="2026-01-01", mode=None):
    return {"backend": backend, "target": target, "kind": kind, "id": id_,
            "content": content, "snippet": None, "rank": rank, "ts": ts,
            "hits": 0, "mode": mode}


# ── RRF ──────────────────────────────────────────────────────────────────────

def test_rrf_collapses_same_target_and_keeps_score_order():
    runs = [
        [hit("base-db", "base-db:1", rank=1, mode="fts", id_=1)],
        [hit("base-db", "base-db:1", rank=2, mode="pointers", id_=1),
         hit("vec", "vec:doc#c1", rank=1, mode="vec", id_=7, kind="doc")],
    ]
    merged = rrf_merge(runs, 5)
    assert len(merged) == 2
    top = merged[0]
    assert top["target"] == "base-db:1"
    assert top["found_by"] == ["fts", "pointers"]
    assert top["score"] == pytest.approx(1 / 61 + 1 / 62)


def test_rrf_limit_and_content_fallback_keeps_backend_identity():
    runs = [[hit("a", "", content="same", mode="fts"),
             hit("b", "", content="same", mode="fts")]]
    merged = rrf_merge(runs, 5)
    assert {m["backend"] for m in merged} == {"a", "b"}   # not collapsed across backends
    assert len(rrf_merge(runs, 1)) == 1


# ── executor ─────────────────────────────────────────────────────────────────

def test_fan_out_runs_in_parallel():
    def slow(value):
        def run():
            time.sleep(0.2)
            return [value]
        return run

    jobs = [("j%d" % i, slow(i)) for i in range(4)]
    t0 = time.time()
    fo = fan_out(jobs, budget_s=2.0, max_workers=4)
    elapsed = time.time() - t0
    assert elapsed < 0.45, "expected parallel fan-out, took %.2fs" % elapsed
    assert [name for name, _ in fo.results] == ["j0", "j1", "j2", "j3"]   # submission order
    assert [r[0] for _, r in fo.results] == [0, 1, 2, 3]


def test_fan_out_isolates_errors_and_reports_timeouts():
    def boom():
        raise RuntimeError("kaputt")

    def sleepy():
        time.sleep(1.0)
        return [{"x": 1}]

    fo = fan_out([("ok", lambda: [{"ok": 1}]), ("bad", boom), ("slow", sleepy)],
                 budget_s=0.25, max_workers=3)
    assert fo.errors and fo.errors[0][0] == "bad" and "RuntimeError: kaputt" in fo.errors[0][1]
    assert fo.timed_out == ["slow"]
    assert [name for name, _ in fo.results] == ["ok"]


# ── explicit search flow ─────────────────────────────────────────────────────

def test_all_mode_is_derived_from_cards_not_hardcoded():
    a = FakeBackend("alpha", ["fts", "pointers"], {"fts": [hit("alpha", "alpha:1", id_=1)]})
    b = FakeBackend("beta", ["vec"], {"vec": [hit("beta", "beta:9", rank=1, id_=9, kind="doc")]})
    backends, cards = make_rack(a, b)
    assert union_modes(cards) == ["fts", "pointers", "vec"]   # no episodic: no backend carries it

    out = explicit_search(backends, cards, SearchRequest(query="x", mode="all", limit=5))
    assert out["capabilities"]["modes"] == ["fts", "pointers", "vec"]
    assert {h["backend"] for h in out["results"]} == {"alpha", "beta"}
    assert out["ran"] == {"alpha": ["fts", "pointers"], "beta": ["vec"]}


def test_unknown_mode_is_honest_error():
    a = FakeBackend("alpha", ["fts"], {})
    backends, cards = make_rack(a)
    out = explicit_search(backends, cards, SearchRequest(query="x", mode="episodic"))
    assert out["error"].startswith("no backend carries mode")


def test_search_flow_is_parallel_and_touch_runs():
    a = FakeBackend("alpha", ["fts", "pointers"],
                    {"fts": [hit("alpha", "alpha:1", id_=1)], "pointers": []}, delay=0.2)
    b = FakeBackend("beta", ["vec"], {"vec": [hit("beta", "beta:9", id_=9, kind="doc")]}, delay=0.2)
    backends, cards = make_rack(a, b)
    t0 = time.time()
    out = explicit_search(backends, cards, SearchRequest(query="x", limit=5))
    assert time.time() - t0 < 0.45      # 3 jobs in parallel, not 3 x 0.2s serial
    assert out["engine_errors"] == []
    assert a.touched == [[1]] and b.touched == [[9]]


def test_search_flow_isolates_a_broken_mode_and_keeps_partial_results():
    a = FakeBackend("alpha", ["fts", "pointers"],
                    {"fts": [hit("alpha", "alpha:1", id_=1)], "pointers": []},
                    boom_mode="pointers")
    backends, cards = make_rack(a)
    out = explicit_search(backends, cards, SearchRequest(query="x", limit=5))
    assert [h["target"] for h in out["results"]] == ["alpha:1"]
    assert out["engine_errors"][0]["mode"] == "pointers"
    assert "RuntimeError" in out["engine_errors"][0]["error"]


def test_cache_scope_separates_partial_and_rack_wide_requests():
    a = FakeBackend("alpha", ["fts"], {"fts": []})
    backends, cards = make_rack(a)
    scoped = explicit_search(backends, cards, SearchRequest(query="Manuel Ostermann", mode="fts", limit=3))
    broad = explicit_search(backends, cards, SearchRequest(query="Manuel Ostermann", mode="all", limit=1))
    assert scoped["cache_scope"]["modes"] == ["fts"]
    assert scoped["cache_scope"]["rack_wide"] is False
    assert broad["cache_scope"]["modes"] == ["fts"]
    assert broad["cache_scope"]["rack_wide"] is True
    assert broad["cache_scope"]["limit"] == 1
    assert scoped["cache_scope"] != broad["cache_scope"]


# ── pinboard ─────────────────────────────────────────────────────────────────

def seed_pinboard(board, hits, query, *, modes=("fts", "pointers", "vec"), rack_wide=True, limit=8):
    return board.seed(hits, query, coverage=frozenset(modes), rack_wide=rack_wide, limit=limit)


def test_pinboard_decay_refresh_and_eviction():
    board = Pinboard(ScopeKey(session="s1"))
    h = hit("base-db", "base-db:33", id_=33, content="Ostermann Urteil")
    seed_pinboard(board, [h], "Manuel Ostermann")
    assert board.snapshot()[0]["score"] == MAX_SCORE

    for _ in range(4):
        assert board.advance_turn() == 0
    assert board.snapshot()[0]["score"] == MAX_SCORE - 4

    # refresh only through fresh results
    seed_pinboard(board, [h], "Ostermann")
    pin = board.snapshot()[0]
    assert pin["score"] == MAX_SCORE and pin["refreshes"] == 1 and pin["age_turns"] == 0

    # decay down to eviction
    for _ in range(MAX_SCORE):
        board.advance_turn()
    assert board.snapshot() == []
    assert board.evicted_total == 1


def test_pinboard_never_refreshes_by_being_looked_up():
    board = Pinboard()
    seed_pinboard(board, [hit("base-db", "base-db:1", id_=1)], "alpha beta")
    board.advance_turn()
    pins, sim = board.lookup("alpha beta")
    assert pins and sim == 1.0
    assert board.snapshot()[0]["score"] == MAX_SCORE - 1   # lookup did not refresh


def test_fts_seeded_pin_never_answers_a_rack_wide_search():
    """T-056: the exact reported case — fts limit=3 then mode=all limit=1."""
    board = Pinboard()
    hits = [hit("base-db", "base-db:%d" % i, id_=i, rank=i) for i in (1, 2, 3)]
    seed_pinboard(board, hits, "Manuel Ostermann", modes=("fts",), rack_wide=False, limit=3)

    # a rack-wide request must NOT be served from an fts-only, non-rack-wide seed
    wide, _sim = board.lookup("Manuel Ostermann", mode="all", rack_wide=True, limit=1)
    assert wide == []

    # an fts request is served, and slicing honours the caller's limit
    narrow, sim = board.lookup("Manuel Ostermann", mode="fts", rack_wide=False, limit=2)
    assert [p.key for p in narrow] == ["base-db:base-db:1", "base-db:base-db:2"]
    assert sim == 1.0

    # after a real rack-wide seed the same pins answer a rack-wide search, capped
    seed_pinboard(board, hits, "Manuel Ostermann", modes=("fts", "pointers", "vec"), rack_wide=True, limit=8)
    wide, _ = board.lookup("Manuel Ostermann", mode="all", rack_wide=True, limit=1)
    assert len(wide) == 1


def test_pinboard_stops_serving_below_min_serve_score_and_invalidates_on_write():
    board = Pinboard()
    seed_pinboard(board, [hit("base-db", "base-db:1", id_=1), hit("vec", "vec:x#c1", kind="doc", id_=2)],
                  "thema")
    for _ in range(MAX_SCORE - MIN_SERVE_SCORE + 1):
        board.advance_turn()
    assert board.snapshot()[0]["score"] == MIN_SERVE_SCORE - 1
    assert board.lookup("thema")[0] == []

    board2 = Pinboard()
    seed_pinboard(board2, [hit("base-db", "base-db:1", id_=1), hit("vec", "vec:x#c1", kind="doc", id_=2)], "thema")
    assert board2.invalidate_backend("vec") == 1
    assert [p["backend"] for p in board2.snapshot()] == ["base-db"]


# ── selection ────────────────────────────────────────────────────────────────

def _pins(*specs):
    return [{"key": k, "backend": "base-db", "score": s, "target": k, "snippet": "text " * 4,
             "content": "", "tokens": 5} for k, s in specs]


def test_selection_respects_budget_and_reports_reasons():
    sel = Selector(SelectionPolicy(budget_tokens=32, max_items=8, enter_score=4))
    snap = _pins(("k1", 9), ("k2", 8), ("k3", 7), ("k4", 2))
    out = sel.select(snap)
    assert out.chosen == ["k1", "k2"]
    reasons = {d["key"]: d["reason"] for d in out.dropped}
    assert reasons.get("k4") == "low_score"
    assert reasons.get("k3") == "budget"
    assert out.tokens <= 32
    assert out.block.startswith("[memrack working memory")


def test_selection_hysteresis_and_stable_order():
    sel = Selector(SelectionPolicy(budget_tokens=500, max_items=8, enter_score=4, keep_score=1))
    first = sel.select(_pins(("a", 9), ("b", 8)))
    assert first.chosen == ["a", "b"]

    # a stays above keep_score but below enter_score -> keeps its slot; order stable
    second = sel.select(_pins(("a", 2), ("b", 8)))
    assert second.chosen == ["a", "b"]

    # a fresh low-score pin does NOT enter (hysteresis)
    third = sel.select(_pins(("a", 2), ("b", 8), ("c", 3)))
    assert "c" not in third.chosen
    assert next(d for d in third.dropped if d["key"] == "c")["reason"] == "low_score"

    # a pin that fell off the board re-enters only at enter_score
    sel.reset()
    fourth = sel.select(_pins(("a", 2), ("b", 8)))
    assert fourth.chosen == ["b"]


# ── import law ───────────────────────────────────────────────────────────────

def test_core_imports_nothing_from_hermes():
    import ast

    banned = ("hermes", "agent", "plugins")
    for path in CORE_DIR.rglob("*.py"):
        tree = ast.parse(path.read_text())
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [a.name for a in node.names]
            elif isinstance(node, ast.ImportFrom):
                modules = [node.module or ""]
            else:
                continue
            for mod in modules:
                root = mod.split(".")[0]
                assert root not in banned, "%s imports Hermes: %s" % (path, mod)
                if "ltm" in path.parts:
                    assert not mod.startswith("memrack_core.wm"), \
                        "LTM must not import WM: %s -> %s" % (path, mod)
