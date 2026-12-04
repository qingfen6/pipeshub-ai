"""What the engine, the stores and the indexes owe the observation layer."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    FactStatus,
    ItemType,
    RecallQuery,
    Scope,
)

SCOPE = Scope(org_id="org", user_id="user")
AGENT = Scope(org_id="org", user_id="user", agent_id="agent")
OTHER = Scope(org_id="org", user_id="other")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _fact(
    fact_id: str,
    text: str,
    *,
    kind: FactKind = FactKind.WORLD,
    sources: tuple[str, ...] = (),
    scope: Scope = SCOPE,
    when: datetime = NOW,
    **extra: object,
) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=kind,
        text=text,
        valid_from=when,
        created_at=NOW,
        source_turn_ids=("t1",),
        source_fact_ids=sources,
        **extra,  # type: ignore[arg-type]
    )


def _observation(
    fact_id: str, text: str, sources: tuple[str, ...], **kw: object
) -> Fact:
    return _fact(fact_id, text, kind=FactKind.OBSERVATION, sources=sources, **kw)


def _engine() -> tuple[WeftMemEngine, InMemoryMemoryStore, InMemoryLexicalIndex]:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    return WeftMemEngine(store, {Channel.LEXICAL: lexical}), store, lexical


def test_an_observation_must_cite_the_facts_it_rests_on() -> None:
    with pytest.raises(ValueError, match="cite"):
        _ = _observation("o", "Nate has turtles", ())


def test_an_observation_is_indexed_and_recalled_apart_from_facts() -> None:
    assert _fact("f", "x").item_type is ItemType.FACT
    assert _observation("o", "x", ("f",)).item_type is ItemType.OBSERVATION
    assert _observation("o", "x", ("f", "g")).proof_count == 2
    assert _fact("f", "x").proof_count == 1


async def test_recall_can_ask_for_observations_only() -> None:
    engine, _, _ = _engine()
    _ = await engine.write_facts(
        [
            _fact("f1", "Nate walked his turtles"),
            _observation("o1", "Nate walks his turtles often", ("f1",)),
        ]
    )
    only = await engine.recall(
        RecallQuery(
            query="turtles", scope=SCOPE, item_types=frozenset({ItemType.OBSERVATION})
        )
    )
    assert [(h.item_type, h.item_id) for h in only.hits] == [
        (ItemType.OBSERVATION, "o1")
    ]
    assert only.hits[0].source_fact_ids == ("f1",)


async def test_prefer_observations_drops_the_facts_an_observation_rests_on() -> None:
    engine, _, _ = _engine()
    _ = await engine.write_facts(
        [
            _fact("f1", "Nate walked his turtles on Monday"),
            _fact("f2", "Nate walked his turtles on Friday"),
            _fact("f3", "Nate bought turtle food"),
            _observation("o1", "Nate walks his turtles weekly", ("f1", "f2")),
        ]
    )
    plain = await engine.recall(RecallQuery(query="Nate turtles", scope=SCOPE))
    assert {h.item_id for h in plain.hits} == {"f1", "f2", "f3", "o1"}

    preferred = await engine.recall(
        RecallQuery(query="Nate turtles", scope=SCOPE, prefer_observations=True)
    )
    # The facts the observation says are gone; the one it does not cover stays.
    assert {h.item_id for h in preferred.hits} == {"f3", "o1"}


async def test_prefer_observations_is_a_no_op_without_an_observation() -> None:
    engine, _, _ = _engine()
    _ = await engine.write_facts([_fact("f1", "Nate walked his turtles")])
    result = await engine.recall(
        RecallQuery(query="turtles", scope=SCOPE, prefer_observations=True)
    )
    assert [h.item_id for h in result.hits] == ["f1"]


async def test_interleave_fusion_is_a_recall_option() -> None:
    engine, _, _ = _engine()
    _ = await engine.write_facts(
        [_fact("f1", "Nate walked his turtles"), _fact("f2", "turtles")]
    )
    result = await engine.recall(
        RecallQuery(query="turtles", scope=SCOPE, fusion="interleave")
    )
    assert {h.item_id for h in result.hits} == {"f1", "f2"}


async def test_interleave_never_calls_the_reranker() -> None:
    class _Boom:
        async def rerank(self, *args: object, **kwargs: object) -> list[object]:
            raise AssertionError("the reranker must not run")

    store = InMemoryMemoryStore()
    engine = WeftMemEngine(
        store,
        {Channel.LEXICAL: InMemoryLexicalIndex()},
        reranker=_Boom(),  # type: ignore[arg-type]
    )
    _ = await engine.write_facts([_fact("f1", "Nate walked his turtles")])
    result = await engine.recall(
        RecallQuery(query="turtles", scope=SCOPE, fusion="interleave")
    )
    assert [h.item_id for h in result.hits] == ["f1"]


# --- replacing and deleting -------------------------------------------------------------


async def test_replace_fact_closes_the_old_version_and_serves_the_new() -> None:
    engine, store, _ = _engine()
    old = _observation("o1", "Nate has one turtle", ("f1",), when=NOW)
    _ = await engine.write_facts([old])
    new = _observation(
        "o2", "Nate has two turtles", ("f1", "f2"), when=NOW + timedelta(days=1)
    )

    await engine.replace_fact(SCOPE, "o1", new)

    [closed] = await store.get_facts(SCOPE, ["o1"])
    assert closed.status is FactStatus.SUPERSEDED
    now = await engine.recall(RecallQuery(query="turtle turtles", scope=SCOPE))
    assert [h.item_id for h in now.hits] == ["o2"]
    # As of a moment before the change, the old version is the one that held.
    then = await engine.recall(
        RecallQuery(query="turtle turtles", scope=SCOPE, as_of=NOW + timedelta(hours=1))
    )
    assert [h.item_id for h in then.hits] == ["o1"]


async def test_delete_facts_removes_from_the_store_and_every_index() -> None:
    engine, store, lexical = _engine()
    _ = await engine.write_facts([_fact("f1", "Nate walked his turtles")])
    _ = await engine.write_facts([_fact("theirs", "Nate walked", scope=OTHER)])

    deleted = await engine.delete_facts(SCOPE, ["f1", "theirs", "missing"])

    assert deleted == ["f1"]
    assert await store.get_facts(SCOPE, ["f1"]) == []
    assert await store.get_facts(OTHER, ["theirs"])
    assert (
        await lexical.search(SCOPE, "turtles", limit=5, item_types=frozenset(ItemType))
        == []
    )


# --- the consolidation cursor ---------------------------------------------------------------


async def test_unconsolidated_lists_active_facts_oldest_event_first() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(_fact("late", "b", when=NOW + timedelta(days=2)))
    await store.put_fact(_fact("early", "a", when=NOW))
    await store.put_fact(_observation("obs", "c", ("early",)))
    await store.put_fact(_fact("read", "d", consolidated_at=NOW))
    await store.put_fact(_fact("theirs", "e", scope=OTHER))
    await store.put_fact(_fact("closed", "f", status=FactStatus.RETRACTED))

    pending = await store.unconsolidated(SCOPE, limit=10)

    assert [f.fact_id for f in pending] == ["early", "late"]
    assert [f.fact_id for f in await store.unconsolidated(SCOPE, limit=1)] == ["early"]
    assert await store.unconsolidated(SCOPE, limit=0) == []


async def test_an_agent_reads_only_what_it_owns() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(_fact("shared", "a"))
    await store.put_fact(_fact("mine", "b", scope=AGENT))
    assert [f.fact_id for f in await store.unconsolidated(AGENT, limit=5)] == ["mine"]


async def test_marking_consolidated_is_recorded_and_can_be_undone() -> None:
    engine, _, _ = _engine()
    fact = _fact("f1", "Nate walked his turtles")
    _ = await engine.write_facts([fact])

    await engine.mark_consolidated(SCOPE, [fact], NOW)
    assert await engine.pending_consolidation(SCOPE, limit=5) == []

    await engine.mark_consolidated(SCOPE, [fact], None)
    assert [f.fact_id for f in await engine.pending_consolidation(SCOPE, limit=5)] == [
        "f1"
    ]


async def test_a_fact_of_another_scope_cannot_be_marked() -> None:
    engine, _, _ = _engine()
    with pytest.raises(ValueError, match="another scope"):
        await engine.mark_consolidated(SCOPE, [_fact("x", "y", scope=OTHER)], NOW)


async def test_a_hit_with_no_event_time_is_dated_by_when_it_was_mentioned() -> None:
    engine, _, _ = _engine()
    mentioned = NOW - timedelta(days=3)
    _ = await engine.write_facts(
        [
            Fact(
                fact_id="o1",
                scope=SCOPE,
                kind=FactKind.OBSERVATION,
                text="Nate keeps turtles",
                created_at=NOW,
                mentioned_at=mentioned,
                source_turn_ids=("t1",),
                source_fact_ids=("f1",),
            )
        ]
    )
    result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
    assert result.hits[0].occurred_at == mentioned
