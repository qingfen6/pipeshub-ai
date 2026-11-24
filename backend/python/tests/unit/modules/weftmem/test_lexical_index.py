from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.modules.weftmem.lexical_index import InMemoryLexicalIndex, tokenize
from app.modules.weftmem.models import ItemType, Scope
from app.modules.weftmem.ports import IndexedItem, OwnershipError

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def item(
    item_id: str,
    text: str,
    scope: Scope = SCOPE,
    *,
    occurred_at: datetime | None = NOW,
    current: bool = True,
    item_type: ItemType = ItemType.TURN,
) -> IndexedItem:
    return IndexedItem(
        item_type=item_type,
        item_id=item_id,
        scope=scope,
        text=text,
        occurred_at=occurred_at,
        current=current,
    )


def test_tokenize_keeps_single_cjk_characters() -> None:
    assert "钱" in tokenize("我丢了钱")


def test_tokenize_splits_cjk_into_bigrams() -> None:
    tokens = tokenize("我住在杭州")
    assert "住在" in tokens
    assert "杭州" in tokens
    assert "我住在杭州" not in tokens


def test_tokenize_lowercases_latin_and_keeps_words_whole() -> None:
    assert tokenize("Deployed Postgres") == ["deployed", "postgres"]


async def test_chinese_query_matches_paraphrase() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州"), item("t2", "用户喜欢猫")])
    hits = await index.search(
        SCOPE, "我住在杭州", limit=10, item_types=frozenset(ItemType)
    )
    assert hits[0].item_id == "t1"
    assert [h.item_id for h in hits] == ["t1"]


async def test_two_character_query_matches() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州")])
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert [h.item_id for h in hits] == ["t1"]


async def test_english_still_matches_by_word() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert(
        [item("t1", "Anna deployed Postgres"), item("t2", "unrelated note")]
    )
    hits = await index.search(
        SCOPE, "postgres", limit=10, item_types=frozenset(ItemType)
    )
    assert [h.item_id for h in hits] == ["t1"]


async def test_search_never_crosses_scopes() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州", OTHER_USER)])
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert hits == []


def test_tokenize_splits_mixed_scripts() -> None:
    assert tokenize("买了iPhone手机") == [
        "买",
        "了",
        "买了",
        "iphone",
        "手",
        "机",
        "手机",
    ]


async def test_mixed_script_query_matches() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户买了iPhone手机")])
    hits = await index.search(SCOPE, "iphone", limit=10, item_types=frozenset(ItemType))
    assert [h.item_id for h in hits] == ["t1"]


async def test_upsert_refuses_to_move_an_id_across_scopes() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州")])
    with pytest.raises(OwnershipError):
        await index.upsert([item("t1", "别人的内容", OTHER_USER)])
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert [h.item_id for h in hits] == ["t1"]


async def test_same_id_of_different_types_coexists() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert(
        [
            item("x", "用户住在杭州"),
            item("x", "用户住在杭州", item_type=ItemType.FACT),
        ]
    )
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert {(h.item_type, h.item_id) for h in hits} == {
        (ItemType.TURN, "x"),
        (ItemType.FACT, "x"),
    }


async def test_agent_delete_cannot_erase_shared_memory() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州")])
    agent = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
    await index.delete(agent, ["t1"])
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert [h.item_id for h in hits] == ["t1"]


async def test_reindexing_replaces_old_text() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州")])
    await index.upsert([item("t1", "用户搬到上海")])
    old = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    new = await index.search(SCOPE, "上海", limit=10, item_types=frozenset(ItemType))
    assert old == []
    assert [h.item_id for h in new] == ["t1"]


async def test_delete_ignores_items_of_another_scope() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州", OTHER_USER)])
    await index.delete(SCOPE, ["t1"])
    hits = await index.search(
        OTHER_USER, "杭州", limit=10, item_types=frozenset(ItemType)
    )
    assert [h.item_id for h in hits] == ["t1"]


async def test_non_current_items_are_hidden_unless_as_of_is_given() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州", current=False)])
    now_hits = await index.search(
        SCOPE, "杭州", limit=10, item_types=frozenset(ItemType)
    )
    past_hits = await index.search(
        SCOPE,
        "杭州",
        limit=10,
        item_types=frozenset(ItemType),
        as_of=NOW + timedelta(days=1),
    )
    assert now_hits == []
    assert [h.item_id for h in past_hits] == ["t1"]


async def test_as_of_excludes_turns_from_the_future() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州", occurred_at=NOW)])
    hits = await index.search(
        SCOPE,
        "杭州",
        limit=10,
        item_types=frozenset(ItemType),
        as_of=NOW - timedelta(days=1),
    )
    assert hits == []


async def test_fact_window_filters_on_event_time() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert(
        [
            IndexedItem(
                item_type=ItemType.FACT,
                item_id="f1",
                scope=SCOPE,
                text="用户住在杭州",
                valid_from=NOW - timedelta(days=10),
                valid_to=NOW - timedelta(days=1),
                current=False,
            )
        ]
    )
    inside = await index.search(
        SCOPE,
        "杭州",
        limit=10,
        item_types=frozenset(ItemType),
        as_of=NOW - timedelta(days=5),
    )
    outside = await index.search(
        SCOPE, "杭州", limit=10, item_types=frozenset(ItemType), as_of=NOW
    )
    assert [h.item_id for h in inside] == ["f1"]
    assert outside == []


async def test_item_types_filter() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州")])
    hits = await index.search(
        SCOPE, "杭州", limit=10, item_types=frozenset({ItemType.FACT})
    )
    assert hits == []


async def test_zero_score_items_are_dropped() -> None:
    index = InMemoryLexicalIndex()
    await index.upsert([item("t1", "用户住在杭州"), item("t2", "completely different")])
    hits = await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
    assert [h.item_id for h in hits] == ["t1"]
