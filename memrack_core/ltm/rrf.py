"""rrf.py — reciprocal rank fusion with per-target collapse (the fusion law).

`rrf_merge(runs, limit)` fuses the per-(backend, mode) result runs of one
search into a single ranked hit list:

- RRF score with k=60: every contributing hit at rank r adds 1 / (60 + r)
  (a missing, non-numeric, boolean or non-positive rank counts as 99; a
  numeric rank is truncated to a positive int, and rank parsing never raises).
- Collapse per target: the pool key is `kernel.contracts.hit_key(hit)` —
  `<backend>:<target>`, or `<backend>:content:<content>` when a hit carries
  no (or a blank) target. Hits of the same backend and target collapse into
  one entry: scores sum, `found_by` becomes the sorted union of the
  contributing modes (or kinds when a hit carries no mode).
- Deterministic order: score desc, then hits (heat) desc, then ts desc,
  then first-seen order (stable sort).
- Output entries carry the complete `HIT_FIELDS` wire shape in wire order,
  with `rank` reassigned to the fused position (1-based); unknown extra
  keys of the input hits are dropped, never fused.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any

from memrack_core.kernel.contracts import HIT_FIELDS, Hit, hit_key

__all__ = ["RRF_K", "rrf_merge"]

RRF_K: int = 60
_FALLBACK_RANK = 99


def _rank_from_text(text: str) -> int | None:
    """Truncate a numeric string to int; `None` when it is not numeric."""
    stripped = text.strip()
    if not stripped:
        return None
    try:
        number = float(stripped)
    except ValueError:
        return None
    if not math.isfinite(number):
        return None
    return int(number)


def _rank_of(hit: Mapping[str, Any]) -> int:
    """Positive rank of one hit; any unusable value counts as 99, never raises."""
    raw = hit.get("rank")
    if raw is None or isinstance(raw, bool):
        return _FALLBACK_RANK
    if isinstance(raw, int):
        value: int | None = raw
    elif isinstance(raw, float):
        value = int(raw) if math.isfinite(raw) else None
    elif isinstance(raw, str):
        value = _rank_from_text(raw)
    else:
        try:
            value = int(raw)
        except (TypeError, ValueError, OverflowError):
            value = None
    if value is None or value <= 0:
        return _FALLBACK_RANK
    return value


def _as_hit_dict(hit: Any, run_index: int, hit_index: int) -> dict[str, Any]:
    if isinstance(hit, Hit):
        return hit.to_dict()
    if isinstance(hit, Mapping):
        return dict(hit)
    raise ValueError(
        f"invalid hit at run {run_index} position {hit_index}: {type(hit).__name__}"
    )


def _collapse_key(hit: Mapping[str, Any]) -> str:
    """Backend-anchored collapse key (blank targets fall back to content)."""
    target = hit.get("target")
    if target is None or str(target).strip() == "":
        return hit_key(
            {
                "backend": str(hit.get("backend") or ""),
                "target": None,
                "content": hit.get("content") or "",
            }
        )
    return hit_key(hit)


def rrf_merge(runs: Sequence[Sequence[Any]], limit: int) -> list[dict[str, Any]]:
    """Fuse `runs` (per-engine hit lists) into at most `limit` wire hits."""
    if isinstance(limit, bool) or not isinstance(limit, int) or limit < 0:
        raise ValueError(f"invalid rrf limit {limit!r} (expected a non-negative int)")
    pool: dict[str, dict[str, Any]] = {}
    for run_index, hits in enumerate(runs or ()):
        for hit_index, raw in enumerate(hits or ()):
            hit = _as_hit_dict(raw, run_index, hit_index)
            key = _collapse_key(hit)
            entry = pool.get(key)
            if entry is None:
                entry = {
                    "backend": hit.get("backend"),
                    "kind": hit.get("kind"),
                    "id": hit.get("id"),
                    "content": hit.get("content"),
                    "target": hit.get("target"),
                    "snippet": hit.get("snippet"),
                    "chunk_id": hit.get("chunk_id"),
                    "source_ref": hit.get("source_ref"),
                    "ref": hit.get("ref"),
                    "rank": hit.get("rank"),
                    "distance": hit.get("distance"),
                    "ts": hit.get("ts"),
                    "hits": hit.get("hits") or 0,
                    "score": 0.0,
                    "found_by": [],
                    "mode": hit.get("mode"),
                    "cached": hit.get("cached"),
                }
                pool[key] = entry
            entry["score"] += 1.0 / (RRF_K + _rank_of(hit))
            entry["found_by"].append(hit.get("mode") or hit.get("kind"))

    merged = list(pool.values())
    merged.sort(key=lambda e: str(e.get("ts") or ""), reverse=True)  # ts DESC (stable)
    merged.sort(key=lambda e: (-e["score"], -(e.get("hits") or 0)))  # score, heat DESC
    merged = merged[:limit]

    out: list[dict[str, Any]] = []
    for position, entry in enumerate(merged, 1):
        entry["found_by"] = sorted({m for m in entry["found_by"] if m})
        entry["rank"] = position
        out.append({name: entry[name] for name in HIT_FIELDS})
    return out
