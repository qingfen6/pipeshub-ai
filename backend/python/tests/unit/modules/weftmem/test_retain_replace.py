"""Retaining a document again replaces what it produced; an index can be rebuilt.

The extractor here is a script, not a model: these tests are about what the
engine does with the facts it is handed.
"""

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
    ItemType,
    RecallQuery,
    RetainItem,
    Role,
    Scope,
    Turn,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.ports import IndexedItem

SCOPE = Scope(org_id="org", user_id="user")
OTHER_USER = Scope(org_id="org", user_id="other")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _fact(fact_id: str, text: str, document_id: str, scope: Scope = SCOPE) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        created_at=NOW,
        source_turn_ids=("t1",),
        document_id=document_id,
        chunk_index=0,
    )


def _item(document_id: str) -> RetainItem:
    return RetainItem(
        content="anything", document_id=document_id, source_turn_ids=("t1",)
    )


class _Script:
    """A `ports.Extractor` that returns what it was told to, or fails."""

    def __init__(self) -> None:
        super().__init__()
        self.facts: list[Fact] = []
        self.error: Exception | None = None

    async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
        del scope, items
        if self.error is not None:
            raise self.error
        return list(self.facts)


def _engine(script: _Script) -> tuple[WeftMemEngine, InMemoryMemoryStore]:
    store = InMemoryMemoryStore()
    engine = WeftMemEngine(
        store, {Channel.LEXICAL: InMemoryLexicalIndex()}, extractor=script
    )
    return engine, store


async def _recall(engine: WeftMemEngine, query: str, scope: Scope = SCOPE) -> set[str]:
    result = await engine.recall(
        RecallQuery(query=query, scope=scope, item_types=frozenset({ItemType.FACT}))
    )
    return {hit.item_id for hit in result.hits}


async def test_retaining_a_document_again_removes_facts_it_no_longer_yields() -> None:
    script = _Script()
    engine, _ = _engine(script)
    script.facts = [
        _fact("f1", "Nate has turtles", "doc"),
        _fact("f2", "Nate lives in Boston", "doc"),
    ]
    _ = await engine.retain(SCOPE, [_item("doc")])

    script.facts = [_fact("f1", "Nate has turtles", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    assert await _recall(engine, "Nate") == {"f1"}


async def test_a_changed_document_replaces_instead_of_accumulating() -> None:
    script = _Script()
    engine, _ = _engine(script)
    script.facts = [_fact("old", "Nate lives in Boston", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    script.facts = [_fact("new", "Nate lives in Chicago", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    assert await _recall(engine, "Nate lives") == {"new"}


async def test_other_documents_and_other_users_are_left_alone() -> None:
    script = _Script()
    engine, _ = _engine(script)
    script.facts = [_fact("other-doc", "Nate has turtles", "doc-b")]
    _ = await engine.retain(SCOPE, [_item("doc-b")])
    script.facts = [_fact("theirs", "Nate has turtles", "doc", scope=OTHER_USER)]
    _ = await engine.retain(OTHER_USER, [_item("doc")])

    script.facts = [_fact("mine", "Nate has turtles", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])
    script.facts = []
    _ = await engine.retain(SCOPE, [_item("doc")])

    assert await _recall(engine, "Nate") == {"other-doc"}
    assert await _recall(engine, "Nate", OTHER_USER) == {"theirs"}


async def test_a_failed_re_extraction_keeps_the_old_facts() -> None:
    script = _Script()
    engine, _ = _engine(script)
    script.facts = [_fact("f1", "Nate has turtles", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    script.error = RuntimeError("model unavailable")
    with pytest.raises(RuntimeError):
        _ = await engine.retain(SCOPE, [_item("doc")])

    assert await _recall(engine, "Nate") == {"f1"}


async def test_a_failing_index_delete_does_not_fail_the_replacement() -> None:
    class _CannotDelete(InMemoryLexicalIndex):
        @override
        async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
            raise RuntimeError("index down")

    script = _Script()
    store = InMemoryMemoryStore()
    engine = WeftMemEngine(store, {Channel.LEXICAL: _CannotDelete()}, extractor=script)
    script.facts = [_fact("old", "Nate lives in Boston", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    script.facts = [_fact("new", "Nate lives in Chicago", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])

    # The ghost is still in the index but the store no longer has it.
    assert await _recall(engine, "Nate lives") == {"new"}


# --- rebuilding an index -----------------------------------------------------


def _turn(turn_id: str, text: str) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=SCOPE,
        conversation_id="c1",
        role=Role.USER,
        speaker="Nate",
        text=text,
        occurred_at=NOW,
    )


async def test_rebuild_index_restores_recall_from_the_store() -> None:
    script = _Script()
    store = InMemoryMemoryStore()
    engine = WeftMemEngine(
        store, {Channel.LEXICAL: InMemoryLexicalIndex()}, extractor=script
    )
    script.facts = [_fact("f1", "Nate has turtles", "doc")]
    _ = await engine.retain(SCOPE, [_item("doc")])
    _ = await engine.write_turns(
        [_turn("t1", "Nate: my turtles are named Hit and Run")]
    )

    # Same system of record, a new, empty index: what a model change or an
    # index outage leaves behind. A persistent channel (the dense one) is meant
    # here; the in-memory lexical channel refills itself on the first recall,
    # see test_lexical_restore.
    fresh = WeftMemEngine(store, {Channel.DENSE: InMemoryLexicalIndex()})
    result = await fresh.recall(RecallQuery(query="turtles", scope=SCOPE))
    assert result.hits == ()

    report = await fresh.rebuild_index(SCOPE)

    assert (report.turns_indexed, report.facts_indexed) == (1, 1)
    result = await fresh.recall(RecallQuery(query="turtles", scope=SCOPE))
    assert {hit.item_id for hit in result.hits} == {"f1", "t1"}


async def test_rebuild_index_only_touches_what_the_scope_owns() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(_fact("mine", "Nate has turtles", "doc"))
    await store.put_fact(_fact("theirs", "Nate has turtles", "doc", OTHER_USER))
    fresh = WeftMemEngine(store, {Channel.DENSE: InMemoryLexicalIndex()})

    report = await fresh.rebuild_index(SCOPE)

    assert report.facts_indexed == 1
    assert await _recall(fresh, "Nate") == {"mine"}
    assert await _recall(fresh, "Nate", OTHER_USER) == set()


async def test_a_rebuild_that_fails_raises() -> None:
    class _Broken(InMemoryLexicalIndex):
        @override
        async def upsert(self, items: Sequence[IndexedItem]) -> None:
            raise RuntimeError("index down")

    store = InMemoryMemoryStore()
    await store.put_fact(_fact("f1", "Nate has turtles", "doc"))
    engine = WeftMemEngine(store, {Channel.LEXICAL: _Broken()})
    with pytest.raises(RuntimeError, match="index down"):
        _ = await engine.rebuild_index(SCOPE)


async def test_rebuilding_an_empty_scope_is_a_no_op() -> None:
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    report = await engine.rebuild_index(SCOPE)
    assert (report.turns_indexed, report.facts_indexed) == (0, 0)
