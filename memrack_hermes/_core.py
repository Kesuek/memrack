"""The Hermes-free core, resolved once: inside the plugin package or beside it.

Packaged plugin: ``memrack_hermes/memrack_core/`` is a subpackage and the
relative branch binds it. Repo checkout: ``memrack_core/`` sits next to
``memrack_hermes/`` and the absolute branch puts the repo root on sys.path.
Every other bridge module imports the core from here.
"""

from __future__ import annotations

from pathlib import Path

try:  # packaged plugin: the core lives inside the plugin directory
    from .memrack_core.contracts import ScopeKey, SearchRequest
    from .memrack_core.ltm.search_flow import explicit_search
    from .memrack_core.wm.pinboard import Pinboard
    from .memrack_core.wm.recall import (
        HINT_INSTRUCTION,
        HintStore,
        RecallHint,
        automatic_recall,
        clean_keywords,
        hint_from_turn,
        ltm_search_binding,
        reactive_recall,
    )
    from .memrack_core.wm.selection import Selector
except ImportError:  # repo checkout: memrack_core/ sits beside memrack_hermes/
    import sys

    _root = str(Path(__file__).resolve().parent.parent)
    if _root not in sys.path:
        sys.path.insert(0, _root)
    from memrack_core.contracts import ScopeKey, SearchRequest
    from memrack_core.ltm.search_flow import explicit_search
    from memrack_core.wm.pinboard import Pinboard
    from memrack_core.wm.recall import (
        HINT_INSTRUCTION,
        HintStore,
        RecallHint,
        automatic_recall,
        clean_keywords,
        hint_from_turn,
        ltm_search_binding,
        reactive_recall,
    )
    from memrack_core.wm.selection import Selector

__all__ = [
    "HINT_INSTRUCTION",
    "HintStore",
    "Pinboard",
    "RecallHint",
    "ScopeKey",
    "SearchRequest",
    "Selector",
    "automatic_recall",
    "clean_keywords",
    "explicit_search",
    "hint_from_turn",
    "ltm_search_binding",
    "reactive_recall",
]
