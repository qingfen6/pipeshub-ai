from __future__ import annotations

from app.modules.weftmem.fusion import RRF_K, pack, rrf
from app.modules.weftmem.models import Channel, ItemType
from app.modules.weftmem.ports import IndexHit


def hit(
    item_id: str, item_type: ItemType = ItemType.FACT, score: float = 1.0
) -> IndexHit:
    return IndexHit(item_type=item_type, item_id=item_id, score=score)


def test_rrf_sums_contributions_across_channels() -> None:
    fused = rrf(
        {
            Channel.LEXICAL: [hit("a"), hit("b")],
            Channel.DENSE: [hit("b"), hit("a")],
        }
    )
    by_id = {entry.item_id: entry for entry in fused}
    assert by_id["a"].score == by_id["b"].score
    assert by_id["a"].ranks == {Channel.LEXICAL: 1, Channel.DENSE: 2}
    assert fused[0].score == 1 / (RRF_K + 1) + 1 / (RRF_K + 2)


def test_one_channel_cannot_vote_twice_for_the_same_item() -> None:
    fused = rrf({Channel.LEXICAL: [hit("a"), hit("a")]})
    assert len(fused) == 1
    assert fused[0].score == 1 / (RRF_K + 1)


def test_ties_break_deterministically() -> None:
    # Each item is ranked first by one channel, so their scores are equal; the
    # order must not depend on which channel happened to be listed first.
    forward = rrf({Channel.LEXICAL: [hit("z")], Channel.DENSE: [hit("a")]})
    backward = rrf({Channel.DENSE: [hit("a")], Channel.LEXICAL: [hit("z")]})
    assert forward[0].score == forward[1].score
    assert [e.item_id for e in forward] == ["a", "z"]
    assert [e.item_id for e in backward] == ["a", "z"]


def test_better_rank_wins() -> None:
    fused = rrf({Channel.DENSE: [hit("z"), hit("a")]})
    assert [e.item_id for e in fused] == ["z", "a"]


def test_same_item_id_with_different_types_stays_separate() -> None:
    fused = rrf(
        {
            Channel.LEXICAL: [hit("x", ItemType.FACT)],
            Channel.DENSE: [hit("x", ItemType.TURN)],
        }
    )
    assert len(fused) == 2


def test_pack_skips_oversized_items_but_keeps_filling() -> None:
    kept, used = pack([("a", 10), ("b", 100), ("c", 5)], 20, lambda item: item[1])
    assert [item[0] for item in kept] == ["a", "c"]
    assert used == 15


def test_pack_with_zero_budget_returns_nothing() -> None:
    kept, used = pack([("a", 0)], 0, lambda item: item[1])
    assert kept == [("a", 0)]
    assert used == 0
