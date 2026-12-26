"""Provider bridge tests — the working-memory loop over the core.

Pins: the static hint block, the three channels (user hashtags, assistant text
line, tool), the "tool hint wins" rule, recall never warming heat, and the
decay that empties the board. Skipped without ``hermes_sdk``.
"""

from __future__ import annotations

import pathlib
import sys

import pytest

pytest.importorskip("hermes_sdk")

_ROOT = pathlib.Path(__file__).resolve().parent.parent
if str(_ROOT) not in sys.path:
    sys.path.insert(0, str(_ROOT))

from hermes_sdk.testing import FakeServices, TestHost  # noqa: E402

from memrack_hermes import plugin  # noqa: E402
from memrack_hermes._core import HINT_INSTRUCTION  # noqa: E402
from memrack_hermes.provider import MemrackProvider  # noqa: E402
from memrack_hermes.rack import SERVICE, Rack  # noqa: E402


class FakeBackend:
    name = "fake"
    best_for = "provider tests"
    limits = "one row per query, two modes"
    search_modes = ("fts", "pointers")

    def __init__(self):
        self.touched = []

    def search(self, query, mode, k):
        return [{"id": 1, "kind": "fact", "content": "row about %s" % query,
                 "target": "fake:1", "backend": "fake",
                 "ts": "2026-12-23T10:00:00.000000Z"}]

    def touch(self, ids):
        self.touched.append(list(ids))


def _provider(tmp_path, session_id="s-1"):
    backend = FakeBackend()
    provider = MemrackProvider()
    provider.initialize(session_id, hermes_home=str(tmp_path), platform="cli")
    SERVICE.install(Rack({"fake": backend}))
    return provider, backend


def test_initialize_binds_the_profile_home_to_the_rack(tmp_path):
    provider = MemrackProvider()
    provider.initialize("s-1", hermes_home=str(tmp_path), platform="cli")
    assert sorted(SERVICE.rack().backends) == ["base-db"]


def test_system_prompt_block_is_the_static_hint_instruction(tmp_path):
    provider, _backend = _provider(tmp_path)
    assert provider.system_prompt_block() == HINT_INSTRUCTION
    assert "RECALL:" in provider.system_prompt_block()


def test_user_hashtags_fill_the_board_and_prefetch_serves_it(tmp_path):
    provider, _backend = _provider(tmp_path)
    assert provider.prefetch("anything") == ""
    assert provider.recall_status() is None

    provider.on_turn_start(1, "bitte #alpha #lever pruefen")
    block = provider.prefetch("alpha lever?")
    assert "row about alpha lever" in block
    status = provider.recall_status()
    assert status is not None and status.count == 1
    assert status.provider_label == "memrack"
    assert provider.last_outcome["published"] == 1


def test_assistant_text_hint_is_read_at_sync_turn(tmp_path):
    provider, _backend = _provider(tmp_path)
    provider.on_turn_start(1, "hallo")
    provider.sync_turn("hallo", "Antwort.\nRECALL: #bravo #check")
    provider.queue_prefetch("naechste frage")
    block = provider.prefetch("bravo check")
    assert "row about bravo check" in block


def test_tool_hint_wins_over_the_text_hint(tmp_path):
    provider, _backend = _provider(tmp_path)
    provider.on_turn_start(1, "hallo")
    with TestHost(plugin, services=FakeServices(profile_home=tmp_path,
                                                session_id="s-1")) as host:
        answer = host.call_tool("memrack_recall_terms", {"keywords": ["alpha", "lever"]})
    assert answer == {"stored": True, "keywords": ["alpha", "lever"]}
    SERVICE.install(Rack({"fake": FakeBackend()}))

    provider.sync_turn("hallo", "Antwort.\nRECALL: #zulu")
    provider.queue_prefetch("x")
    block = provider.prefetch("alpha lever")
    assert "row about alpha lever" in block
    assert "zulu" not in block


def test_recall_never_touches_heat(tmp_path):
    provider, backend = _provider(tmp_path)
    provider.on_turn_start(1, "#alpha")
    provider.sync_turn("q", "a\nRECALL: #bravo")
    provider.queue_prefetch("q")
    provider.prefetch("alpha bravo")
    assert backend.touched == []


def test_decay_empties_the_board_and_clears_the_indicator(tmp_path):
    provider, _backend = _provider(tmp_path)
    provider.on_turn_start(1, "#alpha")
    assert provider.prefetch("alpha")
    for turn in range(2, 14):
        provider.on_turn_start(turn, "weiter")
    assert provider.prefetch("alpha") == ""
    assert provider.recall_status() is None
