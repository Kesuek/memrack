"""tests/core/ltm/test_rrf.py — contract tests for the RRF fusion law (L6)."""

import pytest

from memrack_core.kernel.contracts import HIT_FIELDS, Hit
from memrack_core.ltm.rrf import RRF_K, rrf_merge


def _hit(target="t1", *, backend="db", rank=1, mode="fts", **extra):
    hit = {
        "backend": backend,
        "kind": "fact",
        "id": 1,
        "content": f"content of {target}",
        "target": target,
        "rank": rank,
        "ts": "2026-11-06T01:25:16.123456Z",
        "hits": 0,
        "mode": mode,
    }
    hit.update(extra)
    return hit


def test_rrf_constant_is_60():
    assert RRF_K == 60


def test_single_run_score_is_reciprocal_rank():
    merged = rrf_merge([[_hit(rank=1), _hit(target="t2", rank=2)]], 8)
    assert [m["target"] for m in merged] == ["t1", "t2"]
    assert merged[0]["score"] == pytest.approx(1.0 / 61.0)
    assert merged[1]["score"] == pytest.approx(1.0 / 62.0)


def test_rank_one_beats_rank_two_across_runs():
    run_a = [_hit(target="a", rank=3), _hit(target="b", rank=1)]
    merged = rrf_merge([run_a], 8)
    assert [m["target"] for m in merged] == ["b", "a"]


def test_collapse_per_target_same_backend_sums_scores_and_unions_found_by():
    merged = rrf_merge(
        [
            [_hit(target="wiki:x.md:L1", mode="fts", rank=1)],
            [_hit(target="wiki:x.md:L1", mode="vec", rank=2)],
        ],
        8,
    )
    assert len(merged) == 1
    entry = merged[0]
    assert entry["target"] == "wiki:x.md:L1"
    assert entry["found_by"] == ["fts", "vec"]
    assert entry["score"] == pytest.approx(1.0 / 61.0 + 1.0 / 62.0)


def test_same_target_in_different_backends_does_not_collapse():
    merged = rrf_merge(
        [
            [_hit(target="shared", backend="db", mode="fts")],
            [_hit(target="shared", backend="wiki", mode="fts")],
        ],
        8,
    )
    assert len(merged) == 2
    assert {m["backend"] for m in merged} == {"db", "wiki"}


def test_targetless_hits_fall_back_to_backend_anchored_content_key():
    merged = rrf_merge(
        [
            [_hit(target=None, backend="db", content="same", mode="fts")],
            [_hit(target=None, backend="wiki", content="same", mode="fts")],
        ],
        8,
    )
    assert len(merged) == 2
    assert {m["backend"] for m in merged} == {"db", "wiki"}


def test_targetless_same_backend_same_content_collapses_across_modes():
    merged = rrf_merge(
        [
            [_hit(target=None, backend="db", content="one row", mode="fts")],
            [_hit(target=None, backend="db", content="one row", mode="vec")],
        ],
        8,
    )
    assert len(merged) == 1
    assert merged[0]["found_by"] == ["fts", "vec"]


def test_targetless_same_backend_different_content_stays_separate():
    merged = rrf_merge(
        [
            [_hit(target=None, backend="db", content="alpha", mode="fts")],
            [_hit(target=None, backend="db", content="beta", mode="fts")],
        ],
        8,
    )
    assert len(merged) == 2
    assert {m["content"] for m in merged} == {"alpha", "beta"}


def test_whitespace_only_target_falls_back_to_content_key():
    merged = rrf_merge(
        [
            [_hit(target="   ", content="alpha", mode="fts")],
            [_hit(target="   ", content="beta", mode="fts")],
        ],
        8,
    )
    assert len(merged) == 2
    assert merged[0]["target"] == "   "


def test_tiebreak_heat_desc():
    low = _hit(target="a", rank=1, hits=0, ts="2026-01-01")
    high = _hit(target="b", rank=1, hits=3, ts="2026-12-01")
    merged = rrf_merge([[low], [high]], 8)
    assert [m["target"] for m in merged] == ["b", "a"]


def test_tiebreak_ts_desc_when_score_and_heat_equal():
    older = _hit(target="a", rank=1, hits=0, ts="2026-01-01")
    newer = _hit(target="c", rank=1, hits=0, ts="2026-11-06")
    merged = rrf_merge([[older], [newer]], 8)
    assert [m["target"] for m in merged] == ["c", "a"]


def test_tiebreak_all_equal_keeps_first_seen_order():
    first = _hit(target="a", rank=1, hits=0, ts="2026-01-01")
    second = _hit(target="b", rank=1, hits=0, ts="2026-01-01")
    third = _hit(target="c", rank=1, hits=0, ts="2026-01-01")
    merged = rrf_merge([[first], [second], [third]], 8)
    assert [m["target"] for m in merged] == ["a", "b", "c"]


def test_limit_truncates_after_sorting():
    run = [_hit(target=f"t{i}", rank=i) for i in range(1, 6)]
    merged = rrf_merge([run], 3)
    assert [m["target"] for m in merged] == ["t1", "t2", "t3"]


def test_empty_runs_return_empty_list():
    assert rrf_merge([], 8) == []
    assert rrf_merge([[], []], 8) == []


def test_output_wire_keys_and_order_match_hit_fields():
    merged = rrf_merge([[_hit()]], 8)
    entry = merged[0]
    assert list(entry) == list(HIT_FIELDS)
    assert entry["backend"] == "db"
    assert entry["kind"] == "fact"
    assert entry["mode"] == "fts"
    assert entry["cached"] is None
    assert entry["found_by"] == ["fts"]


def test_rank_is_reassigned_to_fused_position():
    run = [_hit(target="a", rank=4), _hit(target="b", rank=1)]
    merged = rrf_merge([run], 8)
    assert [m["rank"] for m in merged] == [1, 2]
    assert [m["target"] for m in merged] == ["b", "a"]


def test_found_by_falls_back_to_kind_and_dedupes_sorted():
    merged = rrf_merge(
        [
            [_hit(target="a", mode=None, kind="fact", rank=1)],
            [_hit(target="a", mode="fts", rank=1)],
            [_hit(target="a", mode="fts", rank=2)],
        ],
        8,
    )
    assert merged[0]["found_by"] == ["fact", "fts"]


def test_missing_rank_uses_99_denominator():
    hit = _hit()
    del hit["rank"]
    merged = rrf_merge([[hit]], 8)
    assert merged[0]["score"] == pytest.approx(1.0 / 159.0)


@pytest.mark.parametrize(
    "bad_rank",
    [
        "abc",
        "",
        "  ",
        "-3",
        None,
        -3,
        0,
        0.5,
        True,
        False,
        float("nan"),
        float("inf"),
        float("-inf"),
        {"nested": 1},
        [1],
        object(),
    ],
)
def test_invalid_rank_falls_back_to_99_denominator(bad_rank):
    merged = rrf_merge([[_hit(rank=bad_rank)]], 8)
    assert len(merged) == 1
    assert merged[0]["score"] == pytest.approx(1.0 / 159.0)


@pytest.mark.parametrize(
    ("rank", "effective"),
    [
        (1.5, 1),
        (1.9, 1),
        (2.0, 2),
        ("2", 2),
        (" 3 ", 3),
        ("1.5", 1),
    ],
)
def test_numeric_rank_values_are_parsed_and_truncated_to_int(rank, effective):
    merged = rrf_merge([[_hit(rank=rank)]], 8)
    assert merged[0]["score"] == pytest.approx(1.0 / (RRF_K + effective))


def test_bad_rank_orders_below_a_valid_rank():
    good = _hit(target="good", rank=1, ts="2026-01-01")
    broken = _hit(target="broken", rank="abc", ts="2026-12-31")
    merged = rrf_merge([[broken], [good]], 8)
    assert [m["target"] for m in merged] == ["good", "broken"]
    assert [m["rank"] for m in merged] == [1, 2]


def test_bad_rank_ties_keep_heat_then_ts_then_first_seen_order():
    heat = _hit(target="heat", rank=None, hits=2, ts="2026-01-01")
    newer = _hit(target="newer", rank=-1, hits=0, ts="2026-02-01")
    first = _hit(target="first", rank="abc", hits=0, ts="2026-01-01")
    merged = rrf_merge([[first], [heat], [newer]], 8)
    assert [m["target"] for m in merged] == ["heat", "newer", "first"]


def test_mixed_good_and_bad_ranks_do_not_leak_exceptions():
    run = [
        _hit(target="a", rank="abc"),
        _hit(target="b", rank=1),
        _hit(target="c", rank=None),
        _hit(target="d", rank=2),
    ]
    merged = rrf_merge([run], 8)
    assert [m["target"] for m in merged] == ["b", "d", "a", "c"]
    assert merged[0]["score"] == pytest.approx(1.0 / 61.0)
    assert merged[2]["score"] == pytest.approx(1.0 / 159.0)


def test_accepts_hit_objects_as_input():
    hits = [Hit(backend="db", kind="fact", target="t1", rank=1, mode="fts", ts="2026-11-06")]
    merged = rrf_merge([hits], 8)
    assert len(merged) == 1
    assert merged[0]["target"] == "t1"
    assert list(merged[0]) == list(HIT_FIELDS)


def test_scores_are_descending_in_output():
    merged = rrf_merge(
        [
            [_hit(target="a", rank=2)],
            [_hit(target="b", rank=1)],
            [_hit(target="c", rank=1)],
            [_hit(target="c", rank=1)],
        ],
        8,
    )
    scores = [m["score"] for m in merged]
    assert scores == sorted(scores, reverse=True)
    assert merged[0]["target"] == "c"


def test_extra_hit_keys_are_dropped_from_output():
    merged = rrf_merge(
        [[_hit(chunk_idx=7, _vec_backlog=4, debug="nope")]],
        8,
    )
    assert list(merged[0]) == list(HIT_FIELDS)
    assert "chunk_idx" not in merged[0]
    assert "_vec_backlog" not in merged[0]
    assert "debug" not in merged[0]


def test_input_hits_are_not_mutated():
    original = _hit(target="a", mode="fts")
    snapshot = dict(original)
    rrf_merge([[original]], 8)
    assert original == snapshot


def test_invalid_limit_raises():
    with pytest.raises(ValueError):
        rrf_merge([[_hit()]], -1)
    with pytest.raises(ValueError):
        rrf_merge([[_hit()]], "8")
    with pytest.raises(ValueError):
        rrf_merge([[_hit()]], True)
