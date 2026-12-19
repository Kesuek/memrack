"""WM context selection — pinboard snapshot -> dedupe -> priority -> budget ->
stable tail block.

Design constraints (references/dev-goal-2026-12-18.md §Context-Engine-Ziel):
  * deterministic, stable ordering: an item already injected keeps its place
    while it is on the board (prompt-cache stability);
  * hysteresis: entering the injected set needs ``enter_score`` (4), staying in
    it only needs ``keep_score`` (1) — a pin does not flicker in and out;
  * the block goes to the TAIL of the request; new bytes never rewrite the
    cached prefix;
  * the budget is a token budget, not a character count; whatever does not fit
    is reported with its reason (budget / low_score), never silently dropped.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

from ..contracts import estimate_tokens


@dataclass(frozen=True)
class SelectionPolicy:
    budget_tokens: int = 300
    max_items: int = 8
    enter_score: int = 4
    keep_score: int = 1
    max_snippet_chars: int = 240


@dataclass
class Selection:
    block: str = ""
    chosen: list[str] = field(default_factory=list)
    dropped: list[dict[str, Any]] = field(default_factory=list)
    tokens: int = 0

    def as_dict(self) -> dict[str, Any]:
        return {"chosen": list(self.chosen), "dropped": list(self.dropped),
                "tokens": self.tokens, "block": self.block}


class Selector:
    """Stateful across turns: remembers the active set for hysteresis/stability."""

    def __init__(self, policy: SelectionPolicy | None = None) -> None:
        self.policy = policy or SelectionPolicy()
        self._active: list[str] = []

    @property
    def active(self) -> list[str]:
        return list(self._active)

    def reset(self) -> None:
        self._active = []

    def select(self, snapshot: list[dict[str, Any]]) -> Selection:
        pol = self.policy
        by_key = {str(p.get("key")): p for p in snapshot if p.get("key")}

        # 1) active pins stay in their previous order while present and >= keep_score
        ordered: list[str] = []
        seen: set[str] = set()
        for key in self._active:
            p = by_key.get(key)
            if p is None or int(p.get("score") or 0) < pol.keep_score:
                continue
            ordered.append(key)
            seen.add(key)

        # 2) new candidates by deterministic rank, admitted at >= enter_score
        ranked = sorted(
            (p for k, p in by_key.items() if k not in seen),
            key=lambda p: (-int(p.get("score") or 0), str(p.get("key"))),
        )
        for p in ranked:
            key = str(p["key"])
            if int(p.get("score") or 0) >= pol.enter_score:
                ordered.append(key)
                seen.add(key)

        # 3) budget pass — an active item is never dropped for a newcomer
        chosen: list[str] = []
        dropped: list[dict[str, Any]] = []
        lines: list[str] = []
        used = estimate_tokens("[memrack working memory]")
        for key, p in by_key.items():
            if key not in seen:
                dropped.append({"key": key, "reason": "low_score",
                                "score": int(p.get("score") or 0)})
        for key in ordered:
            p = by_key[key]
            if len(chosen) >= pol.max_items:
                dropped.append({"key": key, "reason": "max_items"})
                continue
            text = (p.get("snippet") or p.get("content") or "").replace("\n", " ").strip()
            if len(text) > pol.max_snippet_chars:
                text = text[: pol.max_snippet_chars - 1].rstrip() + "…"
            line = "- [%s · %s · %s] %s" % (p.get("backend") or "?", p.get("score"),
                                             p.get("target") or key, text)
            cost = estimate_tokens(line) + 1
            if used + cost > pol.budget_tokens:
                dropped.append({"key": key, "reason": "budget", "cost": cost,
                                "remaining": max(0, pol.budget_tokens - used)})
                continue
            chosen.append(key)
            lines.append(line)
            used += cost

        self._active = chosen
        if not lines:
            return Selection(dropped=dropped)
        header = "[memrack working memory · %d item(s)]" % len(chosen)
        block = header + "\n" + "\n".join(lines)
        return Selection(block=block, chosen=chosen, dropped=dropped,
                         tokens=estimate_tokens(block))
