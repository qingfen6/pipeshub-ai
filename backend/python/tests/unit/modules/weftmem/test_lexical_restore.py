"""The lexical channel lives in process memory; the store does not. A new
process must refill the channel from the store before the first recall."""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    RecallQuery,
    Role,
    Scope,
    Turn,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.ports import IndexedItem

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
AGENT_A = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
AGENT_B = Scope(org_id="org-1", user_id="user-1", agent_id="agent-b")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def turn(turn_id: str, text: str, scope: Scope = SCOPE) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="c1",
        role=Role.USER,
        speaker="Ann",
        text=text,
        occurred_at=NOW,
    )


def fact(fact_id: str, text: str, scope: Scope = SCOPE) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        created_at=NOW,
        source_turn_ids=("t1",),
    )


class CountingStore(InMemoryMemoryStore):
    def __init__(self) -> None:
        super().__init__()
        self.owned_calls = 0
        self.fail_next = False
        self.gate: asyncio.Event | None = None

    async def owned(self, scope: Scope) -> tuple[list[Turn], list[Fact]]:
        self.owned_calls += 1
        if self.gate is not None:
            _ = await self.gate.wait()
        if self.fail_next:
            self.fail_next = False
            raise RuntimeError("store down")
        return await super().owned(scope)


class CountingIndex:
    """A channel that is persistent elsewhere: it must not be refilled."""

    def __init__(self) -> None:
        self.upserts = 0

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        self.upserts += 1

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        return None

    async def search(self, *args: object, **kwargs: object) -> list[object]:
        return []


async def seeded_store() -> CountingStore:
    """A store that already holds memory, as after a restart."""
    store = CountingStore()
    first_process = WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})
    await first_process.write_turns([turn("t1", "Ann adopted a turtle named Shell")])
    await first_process.write_facts([fact("f1", "Ann has a pet turtle named Shell")])
    return store


def restarted(store: CountingStore) -> WeftMemEngine:
    """A new process: the same store, an empty lexical index."""
    return WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})


async def test_the_lexical_channel_finds_memory_stored_before_a_restart() -> None:
    engine = restarted(await seeded_store())
    result = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert result.candidates[Channel.LEXICAL] == 2
    assert {hit.item_id for hit in result.hits} == {"t1", "f1"}


async def test_the_store_is_read_once_per_user() -> None:
    store = await seeded_store()
    engine = restarted(store)
    store.owned_calls = 0
    for _ in range(3):
        _ = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert store.owned_calls == 1
    _ = await engine.recall(RecallQuery(query="turtle", scope=OTHER_USER))
    assert store.owned_calls == 2


async def test_concurrent_first_recalls_share_one_refill() -> None:
    store = await seeded_store()
    engine = restarted(store)
    store.owned_calls = 0
    results = await asyncio.gather(
        *(engine.recall(RecallQuery(query="turtle", scope=SCOPE)) for _ in range(4))
    )
    assert store.owned_calls == 1
    assert all(r.candidates[Channel.LEXICAL] == 2 for r in results)


async def test_another_user_does_not_see_the_refilled_items() -> None:
    engine = restarted(await seeded_store())
    _ = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    result = await engine.recall(RecallQuery(query="turtle", scope=OTHER_USER))
    assert result.hits == ()
    assert result.candidates[Channel.LEXICAL] == 0


async def test_an_agents_private_memory_is_refilled_but_stays_private() -> None:
    store = CountingStore()
    first = WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})
    await first.write_turns([turn("p1", "the vault code is 4412", AGENT_A)])
    engine = restarted(store)
    # The first reader is a different agent: refilling for the user must not
    # let it see what agent A keeps to itself.
    assert (await engine.recall(RecallQuery(query="vault", scope=AGENT_B))).hits == ()
    seen = await engine.recall(RecallQuery(query="vault", scope=AGENT_A))
    assert [hit.item_id for hit in seen.hits] == ["p1"]


async def test_only_the_lexical_channel_is_refilled() -> None:
    store = await seeded_store()
    dense = CountingIndex()
    engine = WeftMemEngine(
        store,
        {Channel.LEXICAL: InMemoryLexicalIndex(), Channel.DENSE: dense},  # type: ignore[dict-item]
    )
    _ = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert dense.upserts == 0


async def test_a_failed_refill_does_not_fail_recall_and_is_retried() -> None:
    store = await seeded_store()
    engine = restarted(store)
    store.fail_next = True
    first = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert first.hits == ()
    second = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert {hit.item_id for hit in second.hits} == {"t1", "f1"}


async def test_a_recall_that_gives_up_waiting_does_not_abandon_the_refill() -> None:
    store = await seeded_store()
    engine = restarted(store)
    store.owned_calls = 0
    store.gate = asyncio.Event()
    with pytest.raises(asyncio.TimeoutError):
        _ = await asyncio.wait_for(
            engine.recall(RecallQuery(query="turtle", scope=SCOPE)), timeout=0.05
        )
    store.gate.set()
    result = await engine.recall(RecallQuery(query="turtle", scope=SCOPE))
    assert result.candidates[Channel.LEXICAL] == 2
    assert store.owned_calls == 1
