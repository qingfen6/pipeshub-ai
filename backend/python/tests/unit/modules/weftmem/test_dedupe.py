from __future__ import annotations

from datetime import UTC, datetime

from app.modules.weftmem.models import ItemType, RecallHit, dedupe_hits

NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def _hit(item_type: ItemType, item_id: str, text: str, score: float) -> RecallHit:
    return RecallHit(
        item_type=item_type,
        item_id=item_id,
        text=text,
        score=score,
        tokens=len(text.split()),
    )


def test_dedupe_keeps_the_best_ranked_occurrence() -> None:
    hits = [
        _hit(ItemType.TURN, "t1", "lives in Ningbo", 0.9),
        _hit(ItemType.TURN, "t2", "works in ecommerce", 0.8),
        _hit(ItemType.TURN, "t1", "lives in Ningbo", 0.1),
    ]

    unique = dedupe_hits(hits)

    assert [hit.item_id for hit in unique] == ["t1", "t2"]
    # The first occurrence is the higher-scored one, so its score survives.
    assert unique[0].score == 0.9


def test_dedupe_treats_a_turn_and_a_fact_as_different_items() -> None:
    # Ids are global, so the same string can name a turn and a fact; folding
    # them together would silently drop one of the two memories.
    hits = [
        _hit(ItemType.TURN, "same-id", "user asked", 0.5),
        _hit(ItemType.FACT, "same-id", "user lives in Ningbo", 0.4),
    ]

    assert len(dedupe_hits(hits)) == 2


def test_dedupe_leaves_a_unique_list_untouched() -> None:
    hits = [
        _hit(ItemType.TURN, "t1", "a", 0.3),
        _hit(ItemType.TURN, "t2", "b", 0.2),
    ]

    assert dedupe_hits(hits) == hits
