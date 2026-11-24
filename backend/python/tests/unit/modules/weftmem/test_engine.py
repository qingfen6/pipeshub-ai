from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    ItemType,
    RecallQuery,
    Role,
    Scope,
    Turn,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.ports import IndexHit

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


class BrokenChannel:
    """Stands in for a channel whose backend is down."""

    async def upsert(self, items: object) -> None:
        raise RuntimeError("channel down")

    async def delete(self, scope: Scope, item_ids: object) -> None:
        raise RuntimeError("channel down")

    async def search(self, *args: object, **kwargs: object) -> list[IndexHit]:
        raise RuntimeError("channel down")


class FailingDelete(InMemoryLexicalIndex):
    """Indexes and searches normally but cannot delete."""

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        raise RuntimeError("delete failed")


def turn(turn_id: str, text: str, scope: Scope = SCOPE, when: datetime = NOW) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="c1",
        role=Role.USER,
        speaker="Ann",
        text=text,
        occurred_at=when,
    )


def engine() -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )


async def test_write_then_recall() -> None:
    read_write = engine()
    await read_write.write_turns([turn("t1", "用户住在杭州")])
    result = await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))
    assert [hit.item_id for hit in result.hits] == ["t1"]
    assert result.tokens_used > 0
    assert not result.evidence_insufficient


async def test_empty_recall_signals_insufficient_evidence() -> None:
    read_write = engine()
    result = await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))
    assert result.hits == ()
    assert result.evidence_insufficient


async def test_write_rejects_mixed_scopes() -> None:
    read_write = engine()
    with pytest.raises(ValueError, match="share a scope"):
        await read_write.write_turns([turn("t1", "a"), turn("t2", "b", OTHER_USER)])


async def test_recall_never_leaks_another_users_memory() -> None:
    read_write = engine()
    await read_write.write_turns([turn("t1", "用户住在杭州", OTHER_USER)])
    result = await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))
    assert result.hits == ()


async def test_token_budget_truncates_and_reports_usage() -> None:
    read_write = engine()
    await read_write.write_turns(
        [turn("t1", "用户住在杭州，" * 40), turn("t2", "用户吃杭州小笼包")]
    )
    result = await read_write.recall(
        RecallQuery(query="杭州", scope=SCOPE, max_tokens=30)
    )
    assert [hit.item_id for hit in result.hits] == ["t2"]
    assert result.tokens_used <= 30


async def test_a_failing_index_does_not_fail_the_write() -> None:
    read_write = WeftMemEngine(
        InMemoryMemoryStore(),
        {Channel.LEXICAL: InMemoryLexicalIndex(), Channel.DENSE: BrokenChannel()},
    )
    ack = await read_write.write_turns([turn("t1", "用户住在杭州")])
    assert ack.turn_ids == ("t1",)
    result = await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))
    assert [hit.item_id for hit in result.hits] == ["t1"]


async def test_all_channels_failing_raises() -> None:
    read_write = WeftMemEngine(InMemoryMemoryStore(), {Channel.DENSE: BrokenChannel()})
    with pytest.raises(RuntimeError, match="channel down"):
        await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))


async def test_as_of_excludes_future_turns() -> None:
    read_write = engine()
    await read_write.write_turns([turn("t1", "用户住在杭州", when=NOW)])
    result = await read_write.recall(
        RecallQuery(query="杭州", scope=SCOPE, as_of=NOW - timedelta(days=1))
    )
    assert result.hits == ()


async def test_candidates_report_channel_yield() -> None:
    read_write = engine()
    await read_write.write_turns([turn("t1", "用户住在杭州")])
    result = await read_write.recall(RecallQuery(query="杭州", scope=SCOPE))
    assert result.candidates[Channel.LEXICAL] == 1


async def test_item_type_filter_is_honoured() -> None:
    read_write = engine()
    await read_write.write_turns([turn("t1", "用户住在杭州")])
    result = await read_write.recall(
        RecallQuery(query="杭州", scope=SCOPE, item_types=frozenset({ItemType.FACT}))
    )
    assert result.hits == ()


async def test_forget_removes_text_from_every_index() -> None:
    index = InMemoryLexicalIndex()
    read_write = WeftMemEngine(InMemoryMemoryStore(), {Channel.LEXICAL: index})
    await read_write.write_turns([turn("t1", "用户住在杭州")])
    await read_write.write_turns([turn("t2", "用户住在杭州", OTHER_USER)])

    report = await read_write.forget(SCOPE)
    assert (report.turns_deleted, report.facts_deleted) == (1, 0)
    # Checked on the index itself: a store miss would hide a stale index.
    assert (
        await index.search(SCOPE, "杭州", limit=10, item_types=frozenset(ItemType))
        == []
    )
    other = await read_write.recall(RecallQuery(query="杭州", scope=OTHER_USER))
    assert [hit.item_id for hit in other.hits] == ["t2"]


async def test_forget_raises_when_an_index_cannot_delete() -> None:
    read_write = WeftMemEngine(
        InMemoryMemoryStore(),
        {Channel.LEXICAL: InMemoryLexicalIndex(), Channel.DENSE: FailingDelete()},
    )
    await read_write.write_turns([turn("t1", "用户住在杭州")])
    with pytest.raises(RuntimeError, match="delete failed"):
        await read_write.forget(SCOPE)
