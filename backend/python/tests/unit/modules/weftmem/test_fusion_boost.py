"""Fusion and the recall boost are Hindsight's; ours only translates.

`fusion.rrf` hands upstream's `reciprocal_rank_fusion` and `trim_merged_candidates`
the same lists upstream would be given, so these tests pin two things: that
nothing is added on the way through (parity with a direct upstream call), and the
one property of a boost upstream documents -- it decides who survives the cap,
not who wins inside it.
"""

from __future__ import annotations

import pytest

from app.modules.weftmem.fusion import Fused, interleave, rrf
from app.modules.weftmem.models import Channel, ItemType
from app.modules.weftmem.ports import IndexHit
from app.modules.weftmem.vendor.hindsight.search.fusion import reciprocal_rank_fusion
from app.modules.weftmem.vendor.hindsight.search.types import RetrievalResult


def _hit(item_id: str, item_type: ItemType = ItemType.TURN) -> IndexHit:
    return IndexHit(item_type=item_type, item_id=item_id, score=1.0)


def _ids(fused: list[Fused]) -> list[str]:
    return [f.item_id for f in fused]


def test_no_boost_is_plain_fusion() -> None:
    rankings = {
        Channel.LEXICAL: [_hit("a"), _hit("b")],
        Channel.DENSE: [_hit("b"), _hit("a")],
    }
    assert _ids(rrf(rankings)) == _ids(rrf(rankings, boosts={}))


def test_fusion_is_upstreams_fusion() -> None:
    """Same arms in the same order give the same candidates and scores."""
    dense = ["d1", "shared", "d3"]
    lexical = ["l1", "l2", "shared"]
    ours = rrf(
        {
            Channel.LEXICAL: [_hit(i) for i in lexical],
            Channel.DENSE: [_hit(i) for i in dense],
        }
    )
    theirs = reciprocal_rank_fusion(
        [
            [RetrievalResult(id=i, text="", fact_type="turn") for i in dense],
            [RetrievalResult(id=i, text="", fact_type="turn") for i in lexical],
        ]
    )
    assert [(f.item_id, f.score) for f in ours] == [(c.id, c.rrf_score) for c in theirs]


def test_ranks_report_the_channel_each_hit_came_from() -> None:
    fused = rrf(
        {
            Channel.LEXICAL: [_hit("x"), _hit("a")],
            Channel.DENSE: [_hit("a")],
        }
    )
    by_id = {f.item_id: f for f in fused}
    assert by_id["a"].ranks == {Channel.DENSE: 1, Channel.LEXICAL: 2}
    assert by_id["x"].ranks == {Channel.LEXICAL: 1}


def test_a_boost_does_not_reorder_a_pool_within_the_cap() -> None:
    """Upstream: under the cap "the boost does not run"."""
    rankings = {Channel.LEXICAL: [_hit("a")], Channel.DENSE: [_hit("b")]}
    assert _ids(rrf(rankings)) == _ids(rrf(rankings, boosts={Channel.LEXICAL: "high"}))


def test_a_boost_decides_who_survives_the_cap() -> None:
    lexical = [_hit(f"l{n}") for n in range(10)]
    dense = [_hit(f"d{n}") for n in range(10)]
    rankings = {Channel.LEXICAL: lexical, Channel.DENSE: dense}

    plain = _ids(rrf(rankings, max_candidates=5))
    boosted = _ids(rrf(rankings, boosts={Channel.LEXICAL: "high"}, max_candidates=5))

    assert len(plain) == len(boosted) == 5
    assert sum(i.startswith("l") for i in plain) < 5
    # high = rank divisor 8: lexical's 5th hit beats dense's 1st.
    assert boosted == ["l0", "l1", "l2", "l3", "l4"]


def test_a_boost_cannot_invent_an_item() -> None:
    rankings = {Channel.LEXICAL: [_hit("a")], Channel.DENSE: []}
    assert _ids(rrf(rankings, boosts={Channel.DENSE: "high"})) == ["a"]


def test_a_boost_must_be_one_of_upstreams_levels() -> None:
    rankings = {Channel.LEXICAL: [_hit("a")]}
    for bad in ("", "extreme", "2.0"):
        with pytest.raises(ValueError, match="must be one of"):
            _ = rrf(rankings, boosts={Channel.LEXICAL: bad})


def test_the_same_id_as_a_turn_and_a_fact_stays_two_items() -> None:
    fused = rrf(
        {
            Channel.LEXICAL: [_hit("x", ItemType.FACT)],
            Channel.DENSE: [_hit("x", ItemType.TURN)],
        }
    )
    assert {(f.item_type, f.item_id) for f in fused} == {
        (ItemType.FACT, "x"),
        (ItemType.TURN, "x"),
    }


def test_interleave_gives_every_channels_best_hit_a_slot_first() -> None:
    fused = interleave(
        {
            Channel.LEXICAL: [_hit("l1"), _hit("l2"), _hit("l3")],
            Channel.DENSE: [_hit("d1"), _hit("d2")],
        }
    )
    assert _ids(fused) == ["d1", "l1", "d2", "l2", "l3"]


def test_interleave_places_a_shared_hit_once() -> None:
    fused = interleave(
        {
            Channel.LEXICAL: [_hit("s"), _hit("l2")],
            Channel.DENSE: [_hit("s"), _hit("d2")],
        }
    )
    assert _ids(fused) == ["s", "d2", "l2"]
    assert fused[0].ranks == {Channel.DENSE: 1, Channel.LEXICAL: 1}
