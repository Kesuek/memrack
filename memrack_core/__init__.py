"""memrack_core — Hermes-independent prototype of the memrack dev core.

Module plan (references/dev-module-plan-2026-12-18.md):
  contracts        L0 data shapes (ScopeKey, SearchRequest, hit helpers)
  ltm.rrf          LTM fusion law (RRF 60, collapse, deterministic tiebreak)
  ltm.executor     LTM parallel fan-out (time budget, partial results, error isolation)
  ltm.search_flow  LTM explicit search (capability routing from cards, no hardcoded modes)
  wm.pinboard      WM pinboard (generalized SessionBuffer, scope-aware serving)
  wm.selection     WM context selection (dedupe -> priority -> budget -> stable order)

Import law: this package imports nothing from Hermes (agent.*, hermes_*, plugins.*).
"""

__all__ = ["contracts"]
__version__ = "0.1.0-prototype"
