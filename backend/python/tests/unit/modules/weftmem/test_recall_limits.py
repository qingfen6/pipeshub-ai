from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Channel, RecallQuery, Role, Scope, Turn

SCOPE = Scope(org_id="org-1", user_id="user-1")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


async def _engine_with_turns(count: int) -> WeftMemEngine:
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    turns = [
        Turn(
            turn_id=f"t{index}",
            conversation_id="conv-1",
            scope=SCOPE,
            role=Role.USER,
            speaker="Caroline",
            text=f"note number {index} about the harbor trip",
            occurred_at=NOW + timedelta(minutes=index),
        )
        for index in range(count)
    ]
    await engine.write_turns(turns)
    return engine


@pytest.mark.asyncio
async def test_max_hits_caps_the_returned_items() -> None:
    engine = await _engine_with_turns(20)

    result = await engine.recall(
        RecallQuery(query="harbor trip", scope=SCOPE, max_tokens=4096, max_hits=3)
    )

    assert len(result.hits) == 3
    # tokens_used must describe what survived the cap, not what the packer kept.
    assert result.tokens_used == sum(hit.tokens for hit in result.hits)


@pytest.mark.asyncio
async def test_max_hits_absent_keeps_everything_the_budget_allows() -> None:
    engine = await _engine_with_turns(20)

    result = await engine.recall(
        RecallQuery(query="harbor trip", scope=SCOPE, max_tokens=4096)
    )

    assert len(result.hits) > 3


@pytest.mark.asyncio
async def test_max_hits_does_not_invent_items() -> None:
    engine = await _engine_with_turns(2)

    result = await engine.recall(
        RecallQuery(query="harbor trip", scope=SCOPE, max_tokens=4096, max_hits=10)
    )

    assert len(result.hits) == 2
