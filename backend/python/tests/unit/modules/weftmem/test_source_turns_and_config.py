"""The verbatim turns behind a fact, and the settings a deployment may change."""

from __future__ import annotations

import logging
from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

from app.agents.agent_loop import weftmem_wiring
from app.agents.agent_loop.weftmem_wiring import (
    CHUNK_CONTEXT_ENV_VAR,
    CHUNK_SIZE_ENV_VAR,
    CONSOLIDATE_BATCH_ENV_VAR,
    NOTE_SOURCES_HEADER,
    OBSERVATIONS_MISSION_ENV_VAR,
    RETAIN_MISSION_ENV_VAR,
    consolidation_config,
    render_note,
    retain_config,
)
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
    import pytest

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)


def _turn(turn_id: str, text: str, *, at: datetime = NOW) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=SCOPE,
        conversation_id="c1",
        role=Role.USER,
        speaker="Nate",
        text=text,
        occurred_at=at,
    )


def _fact(fact_id: str, text: str, turns: tuple[str, ...]) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=SCOPE,
        kind=FactKind.WORLD,
        text=text,
        created_at=NOW,
        source_turn_ids=turns,
    )


async def _engine() -> WeftMemEngine:
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    _ = await engine.write_turns(
        [
            _turn("t1", "I took Hit and Run to the park yesterday, and they loved it"),
            _turn("t2", "Their favourite spot is the pond by the oak tree"),
            _turn("t3", "Unrelated chatter about the weather"),
        ]
    )
    _ = await engine.write_facts(
        [
            _fact(
                "f1",
                "Nate took his turtles to the park | When: yesterday",
                ("t1", "t2"),
            )
        ]
    )
    return engine


# --- the turns behind a fact -----------------------------------------------------


async def test_the_turns_a_fact_was_read_from_come_back_beside_it() -> None:
    engine = await _engine()
    result = await engine.recall(
        RecallQuery(query="turtles park", scope=SCOPE, include_source_turns=True)
    )
    hit_ids = {hit.item_id for hit in result.hits}
    assert "f1" in hit_ids
    # t2 was not a hit; it is only there because the fact came from it.
    assert [t.item_id for t in result.source_turns] == ["t2"]
    assert result.source_turns[0].text.startswith("Their favourite spot")


async def test_a_turn_that_is_already_a_hit_is_not_repeated() -> None:
    engine = await _engine()
    result = await engine.recall(
        RecallQuery(query="park", scope=SCOPE, include_source_turns=True)
    )
    assert "t1" in {hit.item_id for hit in result.hits}
    assert "t1" not in {t.item_id for t in result.source_turns}


async def test_the_turns_have_a_budget_of_their_own() -> None:
    engine = await _engine()
    plain = await engine.recall(RecallQuery(query="turtles park", scope=SCOPE))
    with_turns = await engine.recall(
        RecallQuery(query="turtles park", scope=SCOPE, include_source_turns=True)
    )
    # They are not counted against the note's budget.
    assert with_turns.tokens_used == plain.tokens_used

    none_fit = await engine.recall(
        RecallQuery(
            query="turtles park",
            scope=SCOPE,
            include_source_turns=True,
            max_source_turn_tokens=1,
        )
    )
    assert none_fit.source_turns == ()


async def test_an_oversized_turn_is_skipped_and_the_next_still_fits() -> None:
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    _ = await engine.write_turns([_turn("long", "word " * 400), _turn("short", "tiny")])
    _ = await engine.write_facts([_fact("f", "Nate says words", ("long", "short"))])

    result = await engine.recall(
        RecallQuery(
            query="Nate says words",
            scope=SCOPE,
            item_types=frozenset({"fact"}),  # type: ignore[arg-type]
            include_source_turns=True,
            max_source_turn_tokens=50,
        )
    )

    assert [t.item_id for t in result.source_turns] == ["short"]


async def test_source_turns_are_off_unless_asked_for() -> None:
    engine = await _engine()
    result = await engine.recall(RecallQuery(query="turtles park", scope=SCOPE))
    assert result.source_turns == ()


async def test_a_turn_after_the_as_of_moment_is_not_shown() -> None:
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    _ = await engine.write_turns(
        [
            _turn("early", "first mention", at=NOW),
            _turn("late", "second mention", at=NOW + timedelta(days=9)),
        ]
    )
    _ = await engine.write_facts(
        [_fact("f", "Nate mentioned something", ("early", "late"))]
    )
    result = await engine.recall(
        RecallQuery(
            query="Nate mentioned something",
            scope=SCOPE,
            include_source_turns=True,
            as_of=NOW + timedelta(days=1),
        )
    )
    assert [t.item_id for t in result.source_turns] == ["early"]


async def test_the_note_shows_the_source_turns_under_a_heading() -> None:
    engine = await _engine()
    result = await engine.recall(
        RecallQuery(query="turtles park", scope=SCOPE, include_source_turns=True)
    )
    note = render_note(result)
    assert note is not None
    lines = note.splitlines()
    heading = lines.index(NOTE_SOURCES_HEADER)
    assert "Their favourite spot" in lines[heading + 1]
    assert all("Their favourite spot" not in line for line in lines[:heading])


async def test_a_note_without_source_turns_is_what_it_was() -> None:
    engine = await _engine()
    result = await engine.recall(RecallQuery(query="turtles park", scope=SCOPE))
    note = render_note(result)
    assert note is not None
    assert NOTE_SOURCES_HEADER not in note


# --- settings -------------------------------------------------------------------------


def test_the_defaults_are_upstreams(monkeypatch: pytest.MonkeyPatch) -> None:
    for name in (
        CHUNK_SIZE_ENV_VAR,
        CHUNK_CONTEXT_ENV_VAR,
        RETAIN_MISSION_ENV_VAR,
        CONSOLIDATE_BATCH_ENV_VAR,
        OBSERVATIONS_MISSION_ENV_VAR,
    ):
        monkeypatch.delenv(name, raising=False)
    retain = retain_config()
    assert (retain.retain_chunk_size, retain.retain_chunk_context_tokens) == (3000, 0)
    assert retain.retain_mission is None
    consolidation = consolidation_config()
    assert consolidation.consolidation_llm_batch_size == 8
    assert consolidation.observations_mission is None


def test_the_settings_a_deployment_may_change(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHUNK_SIZE_ENV_VAR, "2000")
    monkeypatch.setenv(CHUNK_CONTEXT_ENV_VAR, "150")
    monkeypatch.setenv(RETAIN_MISSION_ENV_VAR, "  Remember plans and preferences.  ")
    monkeypatch.setenv(CONSOLIDATE_BATCH_ENV_VAR, "4")
    monkeypatch.setenv(OBSERVATIONS_MISSION_ENV_VAR, "Count repeats.")

    retain = retain_config()
    assert retain.retain_chunk_size == 2000
    assert retain.retain_chunk_context_tokens == 150
    assert retain.retain_mission == "Remember plans and preferences."
    consolidation = consolidation_config()
    assert consolidation.consolidation_llm_batch_size == 4
    assert consolidation.observations_mission == "Count repeats."


def test_a_bad_value_keeps_the_default_and_says_so_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(weftmem_wiring, "_warned_switch", set())
    monkeypatch.setenv(CHUNK_SIZE_ENV_VAR, "huge")
    monkeypatch.setenv(CONSOLIDATE_BATCH_ENV_VAR, "0")
    caplog.set_level(logging.WARNING, logger=weftmem_wiring.logger.name)

    assert retain_config().retain_chunk_size == 3000
    assert retain_config().retain_chunk_size == 3000
    assert consolidation_config().consolidation_llm_batch_size == 8

    messages = [r.getMessage() for r in caplog.records]
    assert sum(CHUNK_SIZE_ENV_VAR in m for m in messages) == 1
    assert sum(CONSOLIDATE_BATCH_ENV_VAR in m for m in messages) == 1


def test_a_chunk_smaller_than_a_few_sentences_is_refused(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(weftmem_wiring, "_warned_switch", set())
    monkeypatch.setenv(CHUNK_SIZE_ENV_VAR, "10")
    assert retain_config().retain_chunk_size == 3000


def test_zero_is_a_legal_context_window(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv(CHUNK_CONTEXT_ENV_VAR, "0")
    assert retain_config().retain_chunk_context_tokens == 0
