"""Idempotent extraction of turns written before WeftMem was enabled."""

from __future__ import annotations

from datetime import UTC, datetime
from typing import TYPE_CHECKING, override

import pytest

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    RetainItem,
    Role,
    Scope,
    Turn,
)
from app.modules.weftmem.ports import Extractor

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.models import RetainItem

SCOPE = Scope(org_id="org", user_id="user")
OTHER = Scope(org_id="org", user_id="other")
NOW = datetime(2026, 12, 3, 10, 0, tzinfo=UTC)


class _Extractor(Extractor):
    def __init__(self) -> None:
        self.items: list[RetainItem] = []

    @override
    async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
        self.items.extend(items)
        return [
            Fact(
                fact_id=f"fact:{item.document_id}",
                scope=scope,
                kind=FactKind.WORLD,
                text=f"remembered {item.content}",
                created_at=NOW,
                source_turn_ids=item.source_turn_ids,
                document_id=item.document_id,
            )
            for item in items
        ]


def _turn(turn_id: str, role: Role, text: str, scope: Scope = SCOPE) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="conversation-1",
        role=role,
        speaker=role.value,
        text=text,
        occurred_at=NOW,
    )


def _engine(extractor: _Extractor) -> tuple[WeftMemEngine, InMemoryMemoryStore]:
    store = InMemoryMemoryStore()
    return (
        WeftMemEngine(
            store,
            {Channel.LEXICAL: InMemoryLexicalIndex()},
            extractor=extractor,
        ),
        store,
    )


@pytest.mark.asyncio
async def test_backfill_only_extracts_unrepresented_user_turns_and_is_idempotent() -> None:
    extractor = _Extractor()
    engine, store = _engine(extractor)
    turns = [
        _turn("u1", Role.USER, "I have two turtles."),
        _turn("a1", Role.ASSISTANT, "What are their names?"),
        _turn("u2", Role.USER, "They are Hit and Run."),
    ]
    await store.put_turns(turns)

    first = await engine.backfill_turns(SCOPE, turns)
    second = await engine.backfill_turns(SCOPE, turns)
    _, facts = await store.owned(SCOPE)

    assert first.turn_ids == ("u1", "u2")
    assert len(first.fact_ids) == 2
    assert second.turn_ids == ()
    assert second.fact_ids == ()
    assert len(extractor.items) == 2
    assert [i.document_id for i in extractor.items] == [
        "backfill:turn:u1",
        "backfill:turn:u2",
    ]
    assert {f.source_turn_ids for f in facts} == {("u1",), ("u2",)}


@pytest.mark.asyncio
async def test_backfill_skips_unknown_turns_and_rejects_changed_content() -> None:
    extractor = _Extractor()
    engine, store = _engine(extractor)
    persisted = _turn("u1", Role.USER, "I have turtles.")
    await store.put_turns([persisted])

    absent = _turn("missing", Role.USER, "not stored")
    ack = await engine.backfill_turns(SCOPE, [absent])
    assert ack.turn_ids == ()
    assert extractor.items == []

    changed = _turn("u1", Role.USER, "different text")
    with pytest.raises(ValueError, match="differs from stored content"):
        await engine.backfill_turns(SCOPE, [changed])
    assert extractor.items == []


@pytest.mark.asyncio
async def test_backfill_rejects_a_turn_from_another_scope() -> None:
    engine, _ = _engine(_Extractor())
    with pytest.raises(ValueError, match="requested scope"):
        await engine.backfill_turns(SCOPE, [_turn("foreign", Role.USER, "secret", OTHER)])


@pytest.mark.asyncio
async def test_failed_backfill_keeps_the_turn_and_writes_no_facts() -> None:
    class _Down(Extractor):
        @override
        async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
            raise RuntimeError("model unavailable")

    store = InMemoryMemoryStore()
    turn = _turn("u1", Role.USER, "I have turtles.")
    _ = await store.put_turns([turn])
    engine = WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})

    with pytest.raises(RuntimeError, match="model unavailable"):
        await engine.backfill_turns(SCOPE, [turn], extractor=_Down())

    stored_turns, facts = await store.owned(SCOPE)
    assert [t.turn_id for t in stored_turns] == ["u1"]
    assert facts == []
