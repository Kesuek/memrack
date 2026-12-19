#!/usr/bin/env python3
"""Demo of the memrack_core prototype (dev stage M1).

Runs the four flows end to end with fake backends and prints the trace:
explicit search (parallel, capability routing) -> pinboard seeding -> turn
decay -> context selection (budget + hysteresis). Hermes-free.

    env -u PYTHONPATH python3 scripts/demo_core_prototype.py
"""
from __future__ import annotations

import pathlib
import sys
import time

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from memrack_core.contracts import ScopeKey, SearchRequest
from memrack_core.ltm.search_flow import explicit_search
from memrack_core.wm.pinboard import Pinboard
from memrack_core.wm.selection import SelectionPolicy, Selector


class FakeBackend:
    def __init__(self, name, modes, hits, delay=0.0):
        self.name, self.modes, self.hits, self.delay = name, modes, hits, delay

    def search(self, query, mode, limit):
        time.sleep(self.delay)
        return [dict(h) for h in self.hits.get(mode, [])][:limit]

    def touch(self, ids):
        print("   touch %-10s ids=%s" % (self.name, ids))

    def card(self):
        return {"modes": list(self.modes)}


def hit(backend, target, rank, text, kind="doc", id_=1):
    return {"backend": backend, "target": target, "kind": kind, "id": id_,
            "content": text, "rank": rank, "ts": "2026-11-28T21:01:12"}


def main() -> None:
    base = FakeBackend("base-db", ["fts", "pointers"], {
        "fts": [hit("base-db", "base-db:33", 1,
                    "LG München I Az. 26 O 9884/25 (Ostermann vs. ZDF/Böhmermann): Klage abgewiesen",
                    kind="fact", id_=33)],
        "pointers": [], "vec": [],
    }, delay=0.01)
    vec = FakeBackend("vec", ["vec"], {
        "vec": [hit("vec", "vec:wiki:sources/26-o-9884-25-geschwarzt-kontext.md#c1", 1,
                    "Kontext-Index zu 26 O 9884/25 — Kläger: Manuel Ostermann, DPolG, "
                    "Beklagte ZDF und Jan Böhmermann", id_=67),
                hit("vec", "vec:wiki:sources/gff-afd-gutachten-teile/teil-5.md#c451", 2,
                    "GFF-Gutachten Randnummer 5724 Manuel Ostermann X-Post", id_=4106)],
    }, delay=0.45)  # the slow CPU embed stand-in

    backends, cards = ({"base-db": base, "vec": vec},
                       {"base-db": base.card(), "vec": vec.card()})
    board = Pinboard(ScopeKey(profile="default", client="hermes", session="demo-session"))
    selector = Selector(SelectionPolicy(budget_tokens=90, max_items=5))

    print("== 1. explicit search (mode=all, limit=3) — parallel fan-out")
    t0 = time.time()
    ans = explicit_search(backends, cards, SearchRequest("Manuel Ostermann", limit=3))
    print("   %.0f ms, modes=%s, ran=%s" % ((time.time() - t0) * 1000,
                                            ans["capabilities"]["modes"], ans["ran"]))
    for i, h in enumerate(ans["results"], 1):
        print("   #%d %-22s %s" % (i, h["backend"], h["target"]))
    print("   cache_scope:", ans["cache_scope"])

    print("== 2. pinboard seed (fresh results only)")
    print("  ", board.seed(ans["results"], "Manuel Ostermann",
                           coverage=frozenset(ans["ran"].keys() and ans["capabilities"]["modes"]),
                           rack_wide=True, limit=3))
    print("   turn %d, pins: %s" % (board.turn, [(p["key"], p["score"]) for p in board.snapshot()]))

    print("== 3. context selection (budget=%d tokens)"
          % selector.policy.budget_tokens)
    sel = selector.select(board.snapshot())
    print("   chosen=%s dropped=%s tokens=%d" % (sel.chosen, sel.dropped, sel.tokens))
    print("   --- tail block ---")
    print("   " + sel.block.replace("\n", "\n   "))

    print("== 4. two turns decay (always runs)")
    for _ in range(2):
        board.advance_turn()
    print("   turn %d, pins: %s" % (board.turn, [(p["key"], p["score"]) for p in board.snapshot()]))

    print("== 5. fts-only seed (limit=3) — no longer answers a rack-wide lookup (T-056)")
    scraper = Pinboard(ScopeKey())
    narrow = explicit_search(backends, cards, SearchRequest("Manuel Ostermann", mode="fts", limit=3))
    scraper.seed(narrow["results"], "Manuel Ostermann", coverage=frozenset(["fts"]),
                 rack_wide=False, limit=3)
    print("   mode=all rack-wide ->", [p.key for p in scraper.lookup("Manuel Ostermann",
                                                                     mode="all", rack_wide=True, limit=1)[0]])
    print("   mode=fts           ->", [p.key for p in scraper.lookup("Manuel Ostermann",
                                                                     mode="fts", rack_wide=False, limit=1)[0]])


if __name__ == "__main__":
    main()
