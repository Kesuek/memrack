"""SDK bridge tests — offline through TestHost; skipped without hermes_sdk.

Pins:
  * the declared tools (schema, strict argument refusal before the rack runs);
  * search runs through the core's explicit search flow (capability modes from
    the cards, RRF answer shape, honest error for an unknown backend);
  * the stdlib floor backend works from a fresh profile home;
  * the memory-provider factory gives a fresh provider per call;
  * the bridge imports Hermes code only through ``hermes_sdk``.
"""

from __future__ import annotations

import ast
import pathlib
import sys

import pytest

pytest.importorskip("hermes_sdk")

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hermes_sdk.providers import MemoryProvider  # noqa: E402
from hermes_sdk.testing import FakeServices, TestHost  # noqa: E402
from hermes_sdk.tools import ArgumentError  # noqa: E402

import memrack_hermes  # noqa: E402
from memrack_hermes import plugin  # noqa: E402
from memrack_hermes.rack import Rack  # noqa: E402

BRIDGE_DIR = _ROOT / "memrack_hermes"


class FakeBackend:
    name = "fake"
    best_for = "bridge tests"
    limits = "one row, two modes"
    search_modes = ("fts", "pointers")

    def search(self, query, mode, k):
        return [{"id": 7, "kind": "fact", "content": "the alpha lever sits in the kitchen",
                 "target": "fake:7", "backend": "fake", "ts": "2026-12-23T10:00:00.000000Z"}]


def _host(profile_home):
    return TestHost(plugin, services=FakeServices(profile_home=profile_home, session_id="s-1"))


def test_search_and_status_are_declared_tools():
    names = {tool.name for tool in plugin.tools}
    assert {"memrack_search", "memrack_status"} <= names
    search = next(tool for tool in plugin.tools if tool.name == "memrack_search")
    schema = search.schema
    assert schema["parameters"]["required"] == ["query"]
    assert set(schema["parameters"]["properties"]) >= {"query", "mode", "backend", "limit"}
    assert search.description


def test_invalid_arguments_are_rejected_before_the_rack_runs(tmp_path):
    with _host(tmp_path) as host:
        with pytest.raises(ArgumentError):
            host.call_tool("memrack_search", {"query": "alpha", "bogus": 1})
        with pytest.raises(ArgumentError):
            host.call_tool("memrack_search", {"query": 7})


def test_search_runs_through_the_core_flow(tmp_path):
    with _host(tmp_path) as host:
        memrack_hermes._service.install(Rack({"fake": FakeBackend()}))
        answer = host.call_tool("memrack_search", {"query": "alpha lever", "limit": 3})
    assert answer["query"] == "alpha lever"
    assert answer["ran"] == {"fake": ["fts", "pointers"]}
    assert answer["engine_errors"] == []
    assert answer["capabilities"]["modes"] == ["fts", "pointers"]
    assert [hit["target"] for hit in answer["results"]] == ["fake:7"]
    assert answer["results"][0]["found_by"] == ["fts", "pointers"]


def test_unknown_backend_is_an_honest_error(tmp_path):
    with _host(tmp_path) as host:
        memrack_hermes._service.install(Rack({"fake": FakeBackend()}))
        answer = host.call_tool("memrack_search", {"query": "alpha", "backend": "nope"})
    assert "unknown backend" in answer["error"]
    assert "fake" in answer["hint"]


def test_base_db_floor_runs_from_a_fresh_profile_home(tmp_path):
    with _host(tmp_path) as host:
        status = host.call_tool("memrack_status", {})
        assert status["backends"] == ["base-db"]
        assert status["cards"]["base-db"]["modes"] == ["fts", "pointers"]
        backend = memrack_hermes._service.rack().backends["base-db"]
        backend.write("explicit", "the alpha lever sits in the kitchen")
        answer = host.call_tool("memrack_search", {"query": "alpha lever"})
    assert answer["ran"] == {"base-db": ["fts", "pointers"]}
    assert [hit["target"].split(":")[0] for hit in answer["results"]] == ["base-db"]
    assert "alpha lever" in answer["results"][0]["content"]


def test_memory_factory_gives_a_fresh_provider_per_call():
    factory = plugin.memory_factory
    assert factory is not None
    first, second = factory(), factory()
    assert isinstance(first, MemoryProvider)
    assert first is not second
    assert first.name == "memrack-dev"
    first.initialize("s-1", hermes_home=str(BRIDGE_DIR), platform="cli")
    assert first._session_id == "s-1"
    assert second._session_id == ""


def test_bridge_imports_hermes_only_through_the_sdk():
    hermes_roots = {"agent", "hermes_cli", "plugins", "tools", "providers", "hermes_sdk"}
    for path in sorted(BRIDGE_DIR.glob("*.py")):
        tree = ast.parse(path.read_text(encoding="utf-8"))
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                roots = [alias.name.split(".")[0] for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and not node.level:
                roots = [(node.module or "").split(".")[0]]
            else:
                continue
            offenders = [root for root in roots if root in hermes_roots and root != "hermes_sdk"]
            assert not offenders, "%s imports %s" % (path.name, offenders)
