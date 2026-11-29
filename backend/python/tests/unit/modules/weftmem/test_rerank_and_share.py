"""Reranker wiring and the turn share: offline tests with fakes.

The real encoder and cross-encoder are not loaded here — a test that downloads
or warms a model is a test that fails on a cold machine. What is asserted is the
wiring: that a reranker can reorder and truncate, that its failure falls back to
fused order, and that facts cannot take the whole note.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    ItemType,
    RecallHit,
    RecallQuery,
    Role,
    Scope,
    Turn,
)

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


class _Reverse:
    """Puts the worst-scoring hit first, so the effect is unmistakable."""

    def __init__(self, *, explode: bool = False) -> None:
        self.calls: list[int] = []
        self._explode = explode

    async def rerank(
        self, query: str, hits: list[RecallHit], *, top_n: int
    ) -> list[RecallHit]:
        self.calls.append(len(hits))
        if self._explode:
            raise RuntimeError("model unavailable")
        return list(reversed(hits))[:top_n]


def _engine(reranker: object | None = None) -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(),
        {Channel.LEXICAL: InMemoryLexicalIndex()},
        reranker=reranker,  # type: ignore[arg-type]
    )


def _turn(index: int, text: str) -> Turn:
    return Turn(
        turn_id=f"t{index}",
        scope=SCOPE,
        conversation_id="c1",
        role=Role.USER,
        speaker="Joanna",
        text=text,
        occurred_at=NOW,
    )


def test_reranker_reorders_and_truncates() -> None:
    async def scenario(reranker: object | None) -> list[str]:
        engine = _engine(reranker)
        await engine.write_turns(
            [_turn(1, "turtles walking"), _turn(2, "turtles again"), _turn(3, "turtles")]
        )
        result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
        return [hit.item_id for hit in result.hits]

    # The assertion compares against the unreranked order rather than a literal:
    # equal-scoring hits may fuse in any stable order, and this test is about the
    # reranker's effect, not about fusion's tie-breaking.
    baseline = asyncio.run(scenario(None))
    assert asyncio.run(scenario(_Reverse())) == list(reversed(baseline))


def test_reranker_failure_keeps_fused_order() -> None:
    async def scenario(reranker: object | None) -> list[str]:
        engine = _engine(reranker)
        await engine.write_turns([_turn(1, "turtles walking"), _turn(2, "turtles")])
        result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
        return [hit.item_id for hit in result.hits]

    baseline = asyncio.run(scenario(None))
    assert asyncio.run(scenario(_Reverse(explode=True))) == baseline


def test_facts_cannot_take_the_whole_note() -> None:
    async def scenario() -> tuple[int, int]:
        engine = _engine()
        await engine.write_turns([_turn(1, "turtles walked twice in total")])
        facts = [
            Fact(
                fact_id=f"f{index}",
                scope=SCOPE,
                kind=FactKind.WORLD,
                text=f"turtles note {index} " + "detail " * 8,
                created_at=NOW,
                source_turn_ids=("t1",),
            )
            for index in range(10)
        ]
        await engine.write_facts(facts)
        result = await engine.recall(
            RecallQuery(query="turtles", scope=SCOPE, max_tokens=200)
        )
        turns = sum(1 for hit in result.hits if hit.item_type is ItemType.TURN)
        return turns, len(result.hits)

    turns, total = asyncio.run(scenario())
    # 40% of 200 tokens is 80, enough for the one turn but not for the facts to
    # crowd it out entirely.
    assert turns >= 1
    assert total > turns
