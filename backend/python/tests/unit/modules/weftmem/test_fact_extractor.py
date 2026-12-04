"""The extractor reads content items through Hindsight's own entry point.

No network and no model: the LLM is a fake that answers in the shape the
vendored extraction expects, and records what it was asked.
"""

from __future__ import annotations

import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

from app.modules.weftmem.adapters.fact_extractor import FactExtractor
from app.modules.weftmem.adapters.hindsight_config import HindsightRetainConfig
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    FactKind,
    ItemType,
    RecallQuery,
    RetainItem,
    Scope,
)
from app.modules.weftmem.vendor.hindsight.response_models import TokenUsage

if TYPE_CHECKING:
    from collections.abc import Callable

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
SESSION_DAY = datetime(2023, 5, 8, 13, 56, tzinfo=UTC)


def _fact_json(what: str, **extra: Any) -> dict[str, Any]:  # noqa: ANN401
    return {
        "what": what,
        "when": "N/A",
        "where": "N/A",
        "who": "N/A",
        "why": "N/A",
        "fact_type": "world",
        "entities": [],
        **extra,
    }


class _FakeLLM:
    """Answers the extraction prompt without a model.

    `answer(user_message)` returns the list of fact dicts for one chunk; the
    default states one fact per chunk, named after the chunk's position.
    """

    def __init__(
        self,
        answer: Callable[[str], list[dict[str, Any]]] | None = None,
        *,
        fail: bool = False,
    ) -> None:
        super().__init__()
        self.prompts: list[str] = []
        self._answer = answer or self._one_per_chunk
        self._fail = fail

    @staticmethod
    def _one_per_chunk(user: str) -> list[dict[str, Any]]:
        found = re.search(r"Chunk: (\d+)/(\d+)", user)
        assert found is not None
        return [_fact_json(f"Fact from chunk {found.group(1)} of {found.group(2)}")]

    async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the port
        user = str(kwargs["messages"][1]["content"])
        self.prompts.append(user)
        if self._fail:
            raise RuntimeError("model unavailable")
        return SimpleNamespace(
            content={"facts": self._answer(user)}, usage=TokenUsage()
        )


def _config(**overrides: Any) -> HindsightRetainConfig:  # noqa: ANN401
    # No retries: a failing fake must fail once, not sleep through backoff.
    return HindsightRetainConfig(llm_max_retries=0, **overrides)


def _extractor(llm: _FakeLLM, **overrides: Any) -> FactExtractor:  # noqa: ANN401
    return FactExtractor(llm, _config(**overrides), now=NOW)  # type: ignore[arg-type]


def _item(
    content: str,
    document_id: str = "doc-1",
    *,
    turns: tuple[str, ...] = ("t1",),
    **fields: Any,  # noqa: ANN401
) -> RetainItem:
    return RetainItem(
        content=content,
        document_id=document_id,
        source_turn_ids=turns,
        event_date=fields.pop("event_date", SESSION_DAY),
        **fields,
    )


def _long_text() -> str:
    # Three paragraphs of ~1,800 characters: 3,000 is the chunk size, so each
    # paragraph ends up alone in its chunk.
    return "\n\n".join(
        f"{marker}-START " + "x" * 1_800 + f" {marker}-END"
        for marker in ("ALPHA", "BRAVO", "CHARLIE")
    )


async def test_an_item_is_chunked_and_each_fact_knows_its_chunk() -> None:
    llm = _FakeLLM()
    facts = await _extractor(llm).extract(SCOPE, [_item(_long_text())])

    assert len(llm.prompts) == 3
    assert [f.text for f in facts] == [
        "Fact from chunk 1 of 3",
        "Fact from chunk 2 of 3",
        "Fact from chunk 3 of 3",
    ]
    assert [f.chunk_index for f in facts] == [0, 1, 2]
    assert {f.document_id for f in facts} == {"doc-1"}
    assert all(f.source_turn_ids == ("t1",) for f in facts)
    assert all(f.scope == SCOPE for f in facts)


async def test_chunk_numbers_restart_in_every_item() -> None:
    """A fact's id may not depend on what else was in the batch."""
    llm = _FakeLLM(lambda _user: [_fact_json("same words")])
    both = await _extractor(llm).extract(
        SCOPE, [_item(_long_text(), "a"), _item(_long_text(), "b")]
    )
    alone = await _extractor(llm).extract(SCOPE, [_item(_long_text(), "b")])

    in_batch = {f.chunk_index for f in both if f.document_id == "b"}
    assert in_batch == {0, 1, 2}
    assert {f.fact_id for f in both if f.document_id == "b"} == {
        f.fact_id for f in alone
    }


async def test_neighbour_text_reaches_the_prompt_only_when_enabled() -> None:
    off = _FakeLLM()
    _ = await _extractor(off).extract(SCOPE, [_item(_long_text())])
    on = _FakeLLM()
    _ = await _extractor(on, retain_chunk_context_tokens=100).extract(
        SCOPE, [_item(_long_text())]
    )

    middle_off = next(p for p in off.prompts if "Chunk: 2/3" in p)
    middle_on = next(p for p in on.prompts if "Chunk: 2/3" in p)
    assert "ALPHA" not in middle_off
    assert "ALPHA-END" in middle_on  # the end of the chunk before it
    assert "CHARLIE-START" in middle_on  # the start of the chunk after it


async def test_text_around_an_item_is_shown_as_read_only_context() -> None:
    llm = _FakeLLM()
    _ = await _extractor(llm, retain_chunk_context_tokens=100).extract(
        SCOPE,
        [
            _item(
                "Nate: Yes, see you there!",
                context_before="Joanna: Are you coming to the tournament?",
            )
        ],
    )
    assert "Are you coming to the tournament?" in llm.prompts[0]


async def test_same_words_in_different_documents_are_different_facts() -> None:
    llm = _FakeLLM(lambda _user: [_fact_json("Nate has two turtles")])
    facts = await _extractor(llm).extract(
        SCOPE, [_item("one", "doc-a"), _item("two", "doc-b")]
    )
    assert len({f.fact_id for f in facts}) == 2


async def test_extracting_the_same_item_again_gives_the_same_ids() -> None:
    llm = _FakeLLM(lambda _user: [_fact_json("Nate has two turtles")])
    first = await _extractor(llm).extract(SCOPE, [_item("one")])
    second = await _extractor(llm).extract(SCOPE, [_item("one")])
    assert [f.fact_id for f in first] == [f.fact_id for f in second]


async def test_an_event_keeps_its_dates_and_the_items_date() -> None:
    llm = _FakeLLM(
        lambda _user: [
            _fact_json(
                "Nate won a tournament",
                fact_kind="event",
                occurred_start="2023-05-07",
                occurred_end="2023-05-07",
            )
        ]
    )
    [fact] = await _extractor(llm).extract(SCOPE, [_item("Nate: I won!")])
    assert fact.valid_from is not None
    assert fact.valid_from.date().isoformat() == "2023-05-07"
    assert fact.mentioned_at is not None
    assert fact.mentioned_at.date().isoformat() == "2023-05-08"


async def test_each_item_is_read_against_its_own_date() -> None:
    llm = _FakeLLM(lambda _user: [_fact_json("something happened")])
    first, second = await _extractor(llm).extract(
        SCOPE,
        [
            _item("a", "d1", event_date=datetime(2023, 1, 3, tzinfo=UTC)),
            _item("b", "d2", event_date=datetime(2023, 6, 9, tzinfo=UTC)),
        ],
    )
    assert first.mentioned_at is not None
    assert second.mentioned_at is not None
    assert first.mentioned_at.date().isoformat() == "2023-01-03"
    assert second.mentioned_at.date().isoformat() == "2023-06-09"
    assert f"{datetime(2023, 1, 3, tzinfo=UTC):%A}" in llm.prompts[0]


async def test_a_placeholder_date_is_an_unknown_date() -> None:
    """Year 1 and 9999 are how a model writes "still going"; not dates."""
    llm = _FakeLLM(
        lambda _user: [
            _fact_json(
                "Nate keeps turtles",
                fact_kind="event",
                occurred_start="2022-03-01",
                occurred_end="9999-12-31T00:00:00Z",
            )
        ]
    )
    [fact] = await _extractor(llm).extract(SCOPE, [_item("Nate: I keep turtles")])
    assert fact.valid_from is not None
    assert fact.valid_to is None


async def test_a_reversed_window_loses_its_end_not_the_fact() -> None:
    llm = _FakeLLM(
        lambda _user: [
            _fact_json(
                "Nate moved",
                fact_kind="event",
                occurred_start="2023-05-07",
                occurred_end="2023-05-01",
            )
        ]
    )
    [fact] = await _extractor(llm).extract(SCOPE, [_item("Nate: I moved")])
    assert fact.valid_from is not None
    assert fact.valid_to is None


async def test_causal_relations_become_fact_ids() -> None:
    llm = _FakeLLM(
        lambda _user: [
            _fact_json("Nate lost his job"),
            _fact_json(
                "Nate moved house",
                causal_relations=[{"target_index": 0, "relation_type": "caused_by"}],
            ),
        ]
    )
    cause, effect = await _extractor(llm).extract(SCOPE, [_item("Nate: rough year")])
    assert cause.caused_by == ()
    assert effect.caused_by == (cause.fact_id,)


async def test_assistant_facts_are_experiences() -> None:
    llm = _FakeLLM(
        lambda _user: [
            _fact_json("The assistant fixed the build", fact_type="assistant"),
            _fact_json("Nate likes turtles"),
        ]
    )
    experience, world = await _extractor(llm).extract(SCOPE, [_item("log")])
    assert experience.kind is FactKind.EXPERIENCE
    assert world.kind is FactKind.WORLD


async def test_entities_and_text_are_kept_as_extracted() -> None:
    llm = _FakeLLM(
        lambda _user: [
            _fact_json(
                "Nate has turtles",
                where="Nate's home",
                who="Nate",
                entities=["Nate", "turtles"],
            )
        ]
    )
    [fact] = await _extractor(llm).extract(SCOPE, [_item("Nate: my turtles")])
    assert fact.text == "Nate has turtles | Where: Nate's home | Involving: Nate"
    assert fact.entities == ("Nate", "turtles")


async def test_entity_names_are_resolved_across_the_items_of_a_batch() -> None:
    answers = iter(
        [
            [_fact_json("Nate has a turtle", entities=["Nate", "turtle"])],
            [_fact_json("Nate has turtles", entities=["nate", "turtles"])],
            [_fact_json("Nate feeds turtles", entities=["Nate", "turtles"])],
        ]
    )
    llm = _FakeLLM(lambda _user: next(answers))
    first, second, third = await _extractor(llm).extract(
        SCOPE, [_item("a", "d1"), _item("b", "d2"), _item("c", "d3")]
    )
    assert first.entities == ("Nate", "turtles")
    assert second.entities == ("Nate", "turtles")
    assert third.entities == ("Nate", "turtles")


async def test_a_failed_call_raises_and_is_not_retried_here() -> None:
    llm = _FakeLLM(fail=True)
    with pytest.raises(RuntimeError):
        _ = await _extractor(llm).extract(SCOPE, [_item("Nate: hi")])
    assert len(llm.prompts) == 1


async def test_no_items_means_no_calls() -> None:
    llm = _FakeLLM()
    assert await _extractor(llm).extract(SCOPE, []) == []
    assert llm.prompts == []


# --- the engine's retain entry point ----------------------------------------


def _engine(extractor: FactExtractor | None) -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(),
        {Channel.LEXICAL: InMemoryLexicalIndex()},
        extractor=extractor,
    )


async def test_retained_facts_are_recallable() -> None:
    llm = _FakeLLM(lambda _user: [_fact_json("Nate has two turtles")])
    engine = _engine(_extractor(llm))
    ack = await engine.retain(SCOPE, [_item("Nate: I have two turtles")])

    assert len(ack.fact_ids) == 1
    result = await engine.recall(
        RecallQuery(query="turtles", scope=SCOPE, item_types=frozenset({ItemType.FACT}))
    )
    assert [hit.item_id for hit in result.hits] == list(ack.fact_ids)


async def test_a_failed_extraction_writes_nothing() -> None:
    engine = _engine(_extractor(_FakeLLM(fail=True)))
    with pytest.raises(RuntimeError):
        _ = await engine.retain(SCOPE, [_item("Nate: hi")])
    result = await engine.recall(RecallQuery(query="Nate", scope=SCOPE))
    assert result.hits == ()


async def test_an_engine_without_an_extractor_says_so() -> None:
    with pytest.raises(RuntimeError, match="extractor"):
        _ = await _engine(None).retain(SCOPE, [_item("Nate: hi")])


async def test_retaining_nothing_is_a_no_op() -> None:
    llm = _FakeLLM()
    ack = await _engine(_extractor(llm)).retain(SCOPE, [])
    assert ack.fact_ids == ()
    assert llm.prompts == []
