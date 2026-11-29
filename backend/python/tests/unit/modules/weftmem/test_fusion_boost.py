"""Channel boosts in fusion (D4): the vendored recall-boost mechanism, wired.

Hindsight's recall boost divides an arm's rank before its 1/(k+rank) contribution
is added, so a preferred arm wins ties without being able to override the others
outright. The tests pin that property, because a boost that can override is a
filter in disguise.
"""

from __future__ import annotations

import pytest

from app.modules.weftmem.fusion import rrf
from app.modules.weftmem.models import Channel, ItemType
from app.modules.weftmem.ports import IndexHit


def _hit(item_id: str) -> IndexHit:
    return IndexHit(item_type=ItemType.TURN, item_id=item_id, score=1.0)


def test_no_boost_is_plain_fusion() -> None:
    rankings = {
        Channel.LEXICAL: [_hit("a"), _hit("b")],
        Channel.DENSE: [_hit("b"), _hit("a")],
    }
    assert [f.item_id for f in rrf(rankings)] == [
        f.item_id for f in rrf(rankings, boosts={})
    ]


def test_boosted_channel_wins_a_tie() -> None:
    # Each item is found by exactly one channel at rank 1, so fusion ties them
    # and only the tie-break decides. The lexicographic tie-break would put "a"
    # first; the boost must move "b" ahead of it.
    rankings = {Channel.LEXICAL: [_hit("a")], Channel.DENSE: [_hit("b")]}
    assert [f.item_id for f in rrf(rankings)] == ["a", "b"]
    boosted = rrf(rankings, boosts={Channel.DENSE: 2.0})
    assert [f.item_id for f in boosted] == ["b", "a"]


def test_boost_cannot_invent_an_item() -> None:
    rankings = {Channel.LEXICAL: [_hit("a")], Channel.DENSE: []}
    assert [f.item_id for f in rrf(rankings, boosts={Channel.DENSE: 10.0})] == ["a"]


def test_boost_must_be_positive() -> None:
    rankings = {Channel.LEXICAL: [_hit("a")]}
    with pytest.raises(ValueError):
        rrf(rankings, boosts={Channel.LEXICAL: 0.0})
