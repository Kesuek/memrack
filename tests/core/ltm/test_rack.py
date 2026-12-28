"""tests/core/ltm/test_rack.py — rack membership, cards, search and status (L6)."""

import ast
import sys
import threading
import time

import pytest

from memrack_core.kernel.contracts import CARD_FIELDS, Card, SearchRequest
from memrack_core.ltm.cards import card_for_backend
from memrack_core.ltm.rack import Rack


class FakeBackend:
    def __init__(self, name="base-db", modes=("fts",), *, hits=None, delay=0.0):
        self.name = name
        self.search_modes = tuple(modes)
        self._hits = hits or {}
        self._delay = delay
        self.calls = []
        self.touched = []

    def card_modes(self):
        return tuple(self.search_modes)

    def search(self, query, mode, k, session_id=""):
        self.calls.append((mode, query, k))
        if self._delay:
            time.sleep(self._delay)
        return [dict(h) for h in self._hits.get(mode, [])]

    def touch(self, ids):
        self.touched.append(list(ids))

    def write(self, kind, content, **kwargs):
        return {"status": "stored"}


def _hit(backend, target, *, hid=1, rank=1):
    return {
        "backend": backend,
        "kind": "fact",
        "id": hid,
        "content": f"content {target}",
        "target": target,
        "rank": rank,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
    }


def test_rack_from_mapping_builds_backends_and_cards():
    be = FakeBackend("base-db", ("fts", "pointers"))
    rack = Rack({"base-db": be})
    assert rack.backends == {"base-db": be}
    assert set(rack.cards) == {"base-db"}
    card = rack.cards["base-db"]
    assert isinstance(card, Card)
    assert card.name == "base-db"
    assert card.modes == ["fts", "pointers"]
    assert card.search is True
    assert card.write is True


def test_rack_from_iterable_keys_by_backend_name():
    a = FakeBackend("wiki", ("fts",))
    b = FakeBackend("base-db", ("fts",))
    rack = Rack([b, a])
    assert set(rack.backends) == {"wiki", "base-db"}
    assert set(rack.cards) == {"wiki", "base-db"}
    assert rack.cards["wiki"] == card_for_backend(a)


def test_rack_card_uses_live_card_modes_probe():
    class Muted(FakeBackend):
        def card_modes(self):
            return ()

    be = Muted("vec", ("vec",))
    rack = Rack([be])
    assert rack.cards["vec"].modes == []
    assert rack.cards["vec"].declared == []
    be.manifest = {"name": "vec", "search": ["vec"]}
    rack.replace_backend("vec", be)
    assert rack.cards["vec"].modes == []
    assert rack.cards["vec"].declared == ["vec"]


def test_rack_constructor_rejects_invalid_inputs():
    with pytest.raises(TypeError):
        Rack(42)
    with pytest.raises(ValueError):
        Rack({"": FakeBackend()})
    with pytest.raises(ValueError):
        Rack({"base-db": None})
    with pytest.raises(ValueError):
        Rack([object()])


def test_rack_search_returns_answer_wire_dict():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:1")]})
    rack = Rack({"base-db": be})
    out = rack.search(SearchRequest(query="Relay Port", mode="fts"))
    assert out["error"] is None
    assert out["query"] == "Relay Port"
    assert [h["target"] for h in out["results"]] == ["b:1"]
    assert out["rack_status"]["base-db"]["participation"] == "searched"
    assert be.calls == [("fts", "Relay Port", 8)]


def test_rack_search_accepts_request_mapping():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:1")]})
    rack = Rack({"base-db": be})
    out = rack.search({"query": "Relay Port", "mode": "fts", "limit": 3})
    assert out["error"] is None
    assert be.calls == [("fts", "Relay Port", 3)]


def test_rack_search_forwards_touch_flag():
    be = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "b:1", hid=5)]})
    rack = Rack({"base-db": be})
    rack.search(SearchRequest(query="Relay Port", mode="fts"), touch=False)
    assert be.touched == []
    rack.search(SearchRequest(query="Relay Port", mode="fts"), touch=True)
    assert be.touched == [[5]]


def test_rack_search_forwards_time_budget():
    slow = FakeBackend("slow", ("fts",), delay=0.5)
    rack = Rack({"slow": slow})
    out = rack.search(SearchRequest(query="Relay Port", mode="fts"), budget_s=0.05)
    assert out["engine_errors"]
    assert "TimeoutError" in out["engine_errors"][0]["error"]


def test_rack_status_shape_and_counts():
    db = FakeBackend("base-db", ("fts", "pointers"))
    wiki = FakeBackend("wiki", ("fts",))
    rack = Rack({"wiki": wiki, "base-db": db})
    status = rack.status()
    assert set(status) == {"backends", "cards", "counts"}
    assert status["backends"] == ["base-db", "wiki"]
    assert list(status["cards"]) == ["base-db", "wiki"]
    assert list(status["cards"]["base-db"]) == list(CARD_FIELDS)
    assert status["cards"]["base-db"]["modes"] == ["fts", "pointers"]
    assert status["counts"] == {
        "backends": 2,
        "cards": 2,
        "search": 2,
        "write": 2,
        "get": 0,
        "pages": 0,
        "ingest": 0,
    }


def test_rack_replace_backend_rebuilds_card_and_search_uses_it():
    old = FakeBackend("base-db", ("fts",), hits={"fts": [_hit("base-db", "old")]})
    new = FakeBackend("base-db", ("fts", "pointers"), hits={"fts": [_hit("base-db", "new")]})
    rack = Rack({"base-db": old})
    card = rack.replace_backend("base-db", new)
    assert isinstance(card, Card)
    assert card.modes == ["fts", "pointers"]
    assert rack.backends["base-db"] is new
    assert rack.cards["base-db"].modes == ["fts", "pointers"]
    out = rack.search(SearchRequest(query="Relay Port", mode="fts"))
    assert [h["target"] for h in out["results"]] == ["new"]
    assert old.calls == [] and new.calls


def test_rack_replace_backend_adds_new_member():
    rack = Rack({"base-db": FakeBackend("base-db")})
    wiki = FakeBackend("wiki", ("fts",))
    rack.replace_backend("wiki", wiki)
    assert set(rack.backends) == {"base-db", "wiki"}
    assert rack.status()["backends"] == ["base-db", "wiki"]


def test_rack_replace_backend_validates_arguments():
    rack = Rack()
    with pytest.raises(ValueError):
        rack.replace_backend("", FakeBackend())
    with pytest.raises(ValueError):
        rack.replace_backend("base-db", None)


def test_empty_rack_status_and_search():
    rack = Rack()
    status = rack.status()
    assert status["backends"] == []
    assert status["cards"] == {}
    assert status["counts"]["backends"] == 0
    out = rack.search(SearchRequest(query="Relay Port"))
    assert out["error"] is None
    assert out["results"] == []
    assert out["hint"].startswith("0 results.")
    assert out["rack_status"] == {}


def test_rack_search_with_real_base_db_is_repeatable(tmp_path):
    from memrack_core.kernel.contracts import SearchRequest as Req
    from memrack_core.ltm.backends.base_db import BaseDbBackend

    be = BaseDbBackend()
    be.initialize(session_id="S1", hermes_home=str(tmp_path))
    try:
        be.write("explicit", "Relay laeuft auf LXC 903")
        be.write("explicit", "Der Relay Port ist 8443")
        rack = Rack({"base-db": be})
        first = rack.search(Req(query="Relay", limit=8), touch=False)
        second = rack.search(Req(query="Relay", limit=8), touch=False)
        status = rack.status()
    finally:
        be.shutdown()
    assert first["error"] is None
    assert len(first["results"]) == 2
    assert [h["target"] for h in first["results"]] == [
        h["target"] for h in second["results"]
    ]
    assert first["rack_status"]["base-db"]["participation"] == "searched"
    assert first["rack_status"]["base-db"]["modes"] == ["fts", "pointers"]
    assert status["cards"]["base-db"]["modes"] == ["fts", "pointers"]
    assert status["counts"]["write"] == 1


def _run_with_fine_switching(body):
    old = sys.getswitchinterval()
    sys.setswitchinterval(1e-6)
    try:
        return body()
    finally:
        sys.setswitchinterval(old)


def test_rack_status_never_sees_torn_backends_and_cards():
    def body():
        rack = Rack({"base-db": FakeBackend("base-db", ("fts",))})
        stop = threading.Event()
        failures = []

        def reader():
            while not stop.is_set() and not failures:
                try:
                    status = rack.status()
                except Exception as exc:
                    failures.append(f"status() raised {type(exc).__name__}: {exc}")
                    return
                if set(status["backends"]) != set(status["cards"]):
                    failures.append(
                        "torn status snapshot: backends=%r cards=%r"
                        % (status["backends"], sorted(status["cards"]))
                    )
                    return
                if status["counts"]["backends"] != len(status["backends"]):
                    failures.append(f"counts mismatch: {status['counts']}")
                    return

        def writer(tag):
            for i in range(120):
                name = f"be-{tag}-{i}"
                rack.replace_backend(name, FakeBackend(name, ("fts",)))

        readers = [threading.Thread(target=reader, daemon=True) for _ in range(3)]
        writers = [
            threading.Thread(target=writer, args=(tag,), daemon=True)
            for tag in range(3)
        ]
        for thread in readers + writers:
            thread.start()
        for thread in writers:
            thread.join()
        stop.set()
        for thread in readers:
            thread.join(timeout=2.0)
        return list(failures)

    failures = _run_with_fine_switching(body)
    assert failures == [], failures[0]


def test_rack_search_uses_frozen_backend_card_snapshot(monkeypatch):
    import memrack_core.ltm.rack as rack_module

    old = FakeBackend("base-db", ("fts",))
    new = FakeBackend("base-db", ("fts", "pointers"))
    rack = Rack({"base-db": old})
    entered = threading.Event()
    replaced = threading.Event()
    seen = {}

    def probe(backends, cards, req, **kwargs):
        seen["backend_before"] = backends.get("base-db")
        seen["modes_before"] = list(cards["base-db"].modes)
        entered.set()
        assert replaced.wait(2.0), "replacement did not run while search was active"
        seen["backend_after"] = backends.get("base-db")
        seen["modes_after"] = list(cards["base-db"].modes)
        return {"backend": seen["backend_after"], "modes": seen["modes_after"]}

    monkeypatch.setattr(rack_module, "explicit_search", probe)

    def run():
        seen["out"] = rack.search(SearchRequest(query="Relay", mode="all"), touch=False)

    worker = threading.Thread(target=run)
    worker.start()
    assert entered.wait(2.0), "search never reached explicit_search"
    rack.replace_backend("base-db", new)
    replaced.set()
    worker.join(timeout=3.0)
    assert not worker.is_alive(), "search blocked behind the rack lock"
    assert seen["modes_before"] == ["fts"]
    assert seen["backend_after"] is old
    assert seen["modes_after"] == ["fts"]


def test_rack_module_has_no_hermes_or_legacy_imports():
    import pathlib

    import memrack_core.ltm.rack as rack_module

    tree = ast.parse(pathlib.Path(rack_module.__file__).read_text(encoding="utf-8"))
    tops = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            for alias in node.names:
                tops.add(alias.name.split(".")[0])
        elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
            tops.add(node.module.split(".")[0])
    assert "memrack" not in tops
    assert "backends" not in tops
    assert "hermes" not in " ".join(tops)
    assert not any(t.startswith("agent") for t in tops)
    assert "concurrent" not in tops
