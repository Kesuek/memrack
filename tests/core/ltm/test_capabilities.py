"""tests/core/ltm/test_capabilities.py — contract tests for derived capabilities (L3)."""

from memrack_core.kernel.contracts import Card
from memrack_core.ltm.backends.base_db import BaseDbBackend
from memrack_core.ltm.capabilities import capabilities_of, union_modes
from memrack_core.ltm.sdk import MemrackBackend


class _AllMethods:
    def search(self, query, mode, k, session_id=""):
        return []

    def write(self, kind, content, **kwargs):
        return {}

    def get(self, target):
        return None

    def put(self, target, content, *, base_rev=None):
        return {}

    def add_source(self, source_ref, **kwargs):
        return {}


def test_capabilities_all_methods_true():
    caps = capabilities_of(_AllMethods())
    assert caps == {
        "search": True,
        "write": True,
        "get": True,
        "pages": True,
        "ingest": True,
    }


def test_capabilities_empty_object_all_false():
    assert capabilities_of(object()) == {
        "search": False,
        "write": False,
        "get": False,
        "pages": False,
        "ingest": False,
    }


def test_capabilities_dict_keys_are_stable_order():
    assert list(capabilities_of(object())) == ["search", "write", "get", "pages", "ingest"]


def test_capabilities_derived_from_callable_not_attribute_presence():
    class Partial:
        search = "yes"  # not callable -> no capability

        def get(self, target):
            return None

        put = None

    assert capabilities_of(Partial()) == {
        "search": False,
        "write": False,
        "get": True,
        "pages": False,
        "ingest": False,
    }


def test_capabilities_base_class_derives_nothing():
    assert not any(capabilities_of(MemrackBackend()).values())


def test_capabilities_base_db_matrix():
    caps = capabilities_of(BaseDbBackend())
    assert caps["search"] is True
    assert caps["write"] is True
    assert caps["get"] is True
    assert caps["pages"] is False
    assert caps["ingest"] is False


def test_union_modes_deterministic_sorted_and_deduped():
    cards = {
        "z": Card(name="z", modes=["m2", "m1"]),
        "a": Card(name="a", modes=["m1", "m3"]),
    }
    assert union_modes(cards) == ["m1", "m3", "m2"]
    assert union_modes(cards) == union_modes(cards)
    assert union_modes(cards, names=["z", "a"]) == ["m1", "m3", "m2"]


def test_union_modes_names_subset():
    cards = {
        "a": Card(name="a", modes=["fts", "pointers"]),
        "b": Card(name="b", modes=["vec"]),
    }
    assert union_modes(cards, names=["b"]) == ["vec"]
    assert union_modes(cards, names=["missing"]) == []


def test_union_modes_accepts_card_sequence_and_mapping_values():
    cards = [Card(name="b", modes=["x"]), Card(name="a", modes=["y", "x"])]
    assert union_modes(cards) == ["y", "x"]
    assert union_modes({"a": {"name": "a", "modes": ["p", "q"]}}) == ["p", "q"]


def test_union_modes_empty():
    assert union_modes({}) == []
    assert union_modes({}, names=["none"]) == []
