"""LTM fusion law — RRF 60 + collapse per target + deterministic tiebreak.

Behaviour-identical port of ``MemrackProvider._rrf_merge`` (v0.12.0) so the
core extraction is a pure move (parity tests pin it).
"""

from __future__ import annotations

from typing import Any

from ..contracts import hit_key

RRF_K = 60.0


def rrf_merge(runs: list[list[dict[str, Any]]], limit: int) -> list[dict[str, Any]]:
    pool: dict[str, dict[str, Any]] = {}
    for hits in runs:
        for hit in hits or []:
            key = hit_key(hit)
            entry = pool.setdefault(key, {
                "backend": hit.get("backend"), "kind": hit.get("kind"),
                "id": hit.get("id"), "content": hit.get("content"),
                "target": hit.get("target"), "snippet": hit.get("snippet"),
                "chunk_id": hit.get("chunk_id"), "source_ref": hit.get("source_ref"),
                "ref": hit.get("ref"), "rank": hit.get("rank"),
                "distance": hit.get("distance"), "ts": hit.get("ts"),
                "hits": hit.get("hits") or 0, "score": 0.0, "found_by": [],
            })
            entry["score"] += 1.0 / (RRF_K + max(1, int(hit.get("rank") or 99)))
            entry["found_by"].append(hit.get("mode") or hit.get("kind"))
    merged = list(pool.values())
    merged.sort(key=lambda e: str(e.get("ts") or ""), reverse=True)       # ts DESC
    merged.sort(key=lambda e: (-e["score"], -(e.get("hits") or 0)))       # stable: score, heat
    merged = merged[:limit]
    for e in merged:
        e["found_by"] = sorted({m for m in e["found_by"] if m})
    return merged
