"""Consolidation: facts become observations, and observations are kept current.

No network and no model: the LLM is a script that answers in the shape the
vendored schema expects, reading the same prompt a real model would; the store
and indexes are the in-memory ones.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any, override

import pytest

from app.modules.weftmem.adapters.hindsight_config import HindsightConsolidationConfig
from app.modules.weftmem.adapters.observation_consolidator import (
    ObservationConsolidator,
)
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

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from app.modules.weftmem.ports import IndexedItem, IndexHit

SCOPE = Scope(org_id="org", user_id="user")
OTHER = Scope(org_id="org", user_id="other")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
WALK_1 = datetime(2022, 10, 25, tzinfo=UTC)
WALK_2 = datetime(2023, 1, 3, tzinfo=UTC)
WALK_3 = datetime(2023, 6, 9, tzinfo=UTC)


def _fact(
    fact_id: str,
    text: str,
    when: datetime,
    *,
    entities: tuple[str, ...] = ("Nate", "turtles"),
    turns: tuple[str, ...] = ("t1",),
    scope: Scope = SCOPE,
) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        entities=entities,
        valid_from=when,
        valid_to=when,
        mentioned_at=when,
        created_at=NOW,
        source_turn_ids=turns,
    )


def _walk(n: int, when: datetime, turn: str) -> Fact:
    return _fact(
        f"walk-{n}",
        f"Nate took his turtles for a walk | When: {when:%Y-%m-%d}",
        when,
        turns=(turn,),
    )


class _Prompt:
    """What the model is shown: the new facts and the observations it may touch."""

    def __init__(self, user: str) -> None:
        super().__init__()
        self.user = user
        self.facts = dict(re.findall(r"^\[(F\d+)\] (.*)$", user, flags=re.MULTILINE))
        self.observations: dict[str, dict[str, Any]] = {}
        for line in user.splitlines():
            stripped = line.strip().rstrip(",")
            if stripped.startswith("{") and '"id": "O' in stripped:
                entry = json.loads(stripped)
                self.observations[entry["id"]] = entry


def _decision(
    fact_id: str,
    *,
    new: list[str] | None = None,
    existing: list[dict[str, str]] | None = None,
    same_as: str | None = None,
    kind: str = "lasting",
) -> dict[str, Any]:
    return {
        "fact_id": fact_id,
        "about": "Nate's turtles",
        "kind": kind,
        "existing": existing or [],
        "adds": "yes" if new else "no",
        "new": new or [],
        "same_as_fact": same_as,
    }


class _Model:
    """Answers the consolidation prompt without a model."""

    def __init__(self, answer: Callable[[_Prompt], dict[str, Any]]) -> None:
        super().__init__()
        self._answer = answer
        self.prompts: list[_Prompt] = []

    async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the port
        prompt = _Prompt(str(kwargs["messages"][1]["content"]))
        self.prompts.append(prompt)
        return SimpleNamespace(content=self._answer(prompt))


async def _no_sleep(_seconds: float) -> None:
    return None


def _engine() -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )


def _consolidator(
    engine: WeftMemEngine,
    model: _Model,
    *,
    batch: int = 8,
    sleep: Callable[[float], Any] = _no_sleep,
) -> ObservationConsolidator:
    return ObservationConsolidator(
        engine,
        model,  # type: ignore[arg-type]
        HindsightConsolidationConfig(consolidation_llm_batch_size=batch),
        now=lambda: NOW,
        sleep=sleep,
    )


async def _observations(engine: WeftMemEngine, query: str = "turtles") -> list[Fact]:
    result = await engine.recall(
        RecallQuery(
            query=query, scope=SCOPE, item_types=frozenset({ItemType.OBSERVATION})
        )
    )
    return await engine.get_facts(SCOPE, [hit.item_id for hit in result.hits])


def _twice(prompt: _Prompt) -> dict[str, Any]:
    return {
        "facts": [
            _decision("F1", new=["Nate took his turtles for a walk twice."]),
            _decision("F2", same_as="F1"),
        ]
    }


async def _two_walks(engine: WeftMemEngine) -> None:
    _ = await engine.write_facts([_walk(1, WALK_1, "t1"), _walk(2, WALK_2, "t9")])


# --- creating ------------------------------------------------------------------


async def test_repeated_facts_become_one_observation_that_cites_them() -> None:
    engine = _engine()
    await _two_walks(engine)
    report = await _consolidator(engine, _Model(_twice)).run(SCOPE)

    [observation] = await _observations(engine)
    assert observation.kind is FactKind.OBSERVATION
    assert observation.text == "Nate took his turtles for a walk twice."
    assert set(observation.source_fact_ids) == {"walk-1", "walk-2"}
    assert observation.proof_count == 2
    assert set(observation.source_turn_ids) == {"t1", "t9"}
    assert observation.entities == ("Nate", "turtles")
    # Upstream's bounds rule: earliest start, latest end and mention.
    assert observation.valid_from == WALK_1
    assert observation.valid_to == WALK_2
    assert observation.mentioned_at == WALK_2
    assert (report.facts_read, report.created, report.updated) == (2, 1, 0)


async def test_the_sources_are_kept_beside_the_observation() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)

    result = await engine.recall(RecallQuery(query="turtles walk", scope=SCOPE))
    kinds = {hit.item_type for hit in result.hits}
    assert kinds == {ItemType.FACT, ItemType.OBSERVATION}


async def test_a_second_pass_reads_only_what_is_new() -> None:
    engine = _engine()
    await _two_walks(engine)
    model = _Model(_twice)
    consolidator = _consolidator(engine, model)
    _ = await consolidator.run(SCOPE)
    assert len(model.prompts) == 1

    report = await consolidator.run(SCOPE)
    assert report.facts_read == 0
    assert len(model.prompts) == 1


async def test_what_the_model_is_shown_is_upstreams_prompt() -> None:
    engine = _engine()
    await _two_walks(engine)
    model = _Model(_twice)
    _ = await _consolidator(engine, model).run(SCOPE)

    [prompt] = model.prompts
    # Oldest first, named F1.. with their dates, so a later fact reads as the change.
    assert list(prompt.facts) == ["F1", "F2"]
    assert "2022-10-25" in prompt.facts["F1"]
    assert "occurred_start=2022-10-25" in prompt.facts["F1"]
    assert "## MISSION" in prompt.user


async def test_a_momentary_fact_records_nothing_and_is_not_read_again() -> None:
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])
    model = _Model(lambda _p: {"facts": [_decision("F1", kind="momentary")]})
    consolidator = _consolidator(engine, model)

    report = await consolidator.run(SCOPE)

    assert report.created == 0
    assert await _observations(engine) == []
    assert (await consolidator.run(SCOPE)).facts_read == 0


async def test_a_batch_unaddressed_fact_is_reasked_after_valid_actions_apply() -> None:
    engine = _engine()
    await _two_walks(engine)
    calls: list[int] = []

    def answer(prompt: _Prompt) -> dict[str, Any]:
        calls.append(len(prompt.facts))
        if len(calls) == 1:
            return {"facts": [_decision("F1", new=["Two walks."])]}
        return {"facts": [_decision("F1", new=["Another walk."])]}

    report = await _consolidator(engine, _Model(answer)).run(SCOPE)

    _, facts = await engine._store.owned(SCOPE)  # pyright: ignore[reportPrivateUsage]
    observations = [
        f
        for f in facts
        if f.kind is FactKind.OBSERVATION and f.status is FactStatus.ACTIVE
    ]
    assert calls == [2, 1]
    assert {o.text for o in observations} == {"Two walks.", "Another walk."}
    assert report.created == 2
    assert await engine.pending_consolidation(SCOPE, limit=10) == []


async def test_a_singleton_unaddressed_fact_is_settled_without_another_call() -> None:
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])
    calls = 0

    def omit(_prompt: _Prompt) -> dict[str, Any]:
        nonlocal calls
        calls += 1
        return {"facts": []}

    model = _Model(omit)
    consolidator = _consolidator(engine, model)

    first = await consolidator.run(SCOPE)
    assert first.facts_read == 1
    assert len(model.prompts) == 1
    assert first.failed == 0
    assert await engine.pending_consolidation(SCOPE, limit=5) == []


async def test_a_momentary_skip_is_an_explicitly_handled_decision() -> None:
    engine = _engine()
    await _two_walks(engine)
    model = _Model(
        lambda prompt: {
            "facts": [_decision(alias, kind="momentary") for alias in prompt.facts]
        }
    )

    report = await _consolidator(engine, model).run(SCOPE)

    assert report.failed == 0
    assert await engine.pending_consolidation(SCOPE, limit=10) == []
    assert await _observations(engine) == []


class _DenseProbe:
    def __init__(self, score: float) -> None:
        self.score = score
        self.calls = 0

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        from app.modules.weftmem.ports import IndexHit

        self.calls += 1
        return [IndexHit(ItemType.OBSERVATION, "old-observation", self.score)]

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        return None

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        return None


async def test_semantic_duplicate_observation_is_adjudicated_and_merged() -> None:

    engine = _engine()
    old = Fact(
        fact_id="old-observation",
        scope=SCOPE,
        kind=FactKind.OBSERVATION,
        text="Nate enjoys taking his turtles for walks.",
        created_at=NOW,
        source_turn_ids=("t0",),
        source_fact_ids=("old-source",),
    )
    _ = await engine.write_facts([old])
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])
    dense = _DenseProbe(0.99)
    engine._channels[Channel.DENSE] = dense  # pyright: ignore[reportPrivateUsage]

    class _DedupModel(_Model):
        @override
        async def call(self, **kwargs: Any) -> Any:
            content = kwargs["messages"][0]["content"]
            if "[EXISTING]" in content:
                return SimpleNamespace(
                    content={
                        "action": "merge",
                        "text": "Nate enjoys walking his turtles twice.",
                    }
                )
            return await super().call(**kwargs)

    model = _DedupModel(
        lambda _p: {
            "facts": [_decision("F1", new=["Nate enjoys walking his turtles twice."])]
        }
    )
    report = await _consolidator(engine, model).run(SCOPE)

    # The first call is the ordinary relation search; the second is the
    # observation-anchored dense dedup probe.
    assert dense.calls == 2
    assert report.created == 0
    assert report.updated == 1
    history = await engine._store.owned(SCOPE)  # pyright: ignore[reportPrivateUsage]
    observations = [
        f
        for f in history[1]
        if f.kind is FactKind.OBSERVATION and f.status is FactStatus.ACTIVE
    ]
    assert len(observations) == 1
    assert observations[0].text == "Nate enjoys walking his turtles twice."
    assert set(observations[0].source_fact_ids) == {"old-source", "walk-1"}


async def test_semantic_observation_below_threshold_does_not_call_dedup_llm() -> None:
    engine = _engine()
    await engine.write_facts([_walk(1, WALK_1, "t1")])
    dense = _DenseProbe(0.5)
    engine._channels[Channel.DENSE] = dense  # pyright: ignore[reportPrivateUsage]
    model = _Model(
        lambda prompt: {"facts": [_decision("F1", new=["A distinct observation."])]}
    )

    report = await _consolidator(engine, model).run(SCOPE)

    assert dense.calls == 2
    assert report.created == 1
    assert len(model.prompts) == 1


async def test_a_create_that_repeats_a_shown_observation_is_dropped() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)

    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])
    again = _Model(
        lambda _p: {
            "facts": [_decision("F1", new=["Nate took his turtles for a walk twice."])]
        }
    )
    report = await _consolidator(engine, again).run(SCOPE)

    assert report.created == 0
    assert len(await _observations(engine)) == 1


# --- updating ---------------------------------------------------------------------


def _changes(text: str) -> Callable[[_Prompt], dict[str, Any]]:
    def answer(prompt: _Prompt) -> dict[str, Any]:
        [oid] = prompt.observations
        return {
            "facts": [
                _decision(
                    "F1",
                    existing=[
                        {
                            "observation_id": oid,
                            "observation_about": "Nate's turtles",
                            "effect": "changes",
                            "text": text,
                        }
                    ],
                )
            ]
        }

    return answer


async def test_a_later_fact_rewrites_the_observation_and_keeps_the_old_one() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)
    [before] = await _observations(engine)

    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])
    model = _Model(_changes("Nate took his turtles for a walk three times."))
    report = await _consolidator(engine, model).run(SCOPE)

    # The model was shown the observation, and which one is closest to the fact.
    [prompt] = model.prompts
    assert "closest existing observations: O1" in prompt.user
    assert prompt.observations["O1"]["text"] == before.text
    assert prompt.observations["O1"]["proof_count"] == 2

    assert report.updated == 1
    [after] = await _observations(engine)
    assert after.text == "Nate took his turtles for a walk three times."
    assert set(after.source_fact_ids) == {"walk-1", "walk-2", "walk-3"}
    assert after.valid_from == WALK_1
    assert after.valid_to == WALK_3
    assert set(after.source_turn_ids) == {"t1", "t9", "t20"}
    # The earlier version is a closed version of this one, not gone.
    [closed] = await engine.get_facts(SCOPE, [before.fact_id])
    assert closed.status is FactStatus.SUPERSEDED
    assert closed.superseded_by == after.fact_id
    recalled = await engine.recall(
        RecallQuery(
            query="turtles",
            scope=SCOPE,
            item_types=frozenset({ItemType.OBSERVATION}),
            include_history=True,
        )
    )
    assert [h.text for h in recalled.hits[0].history] == [before.text]


async def test_an_update_naming_an_observation_it_was_not_shown_is_rejected() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)
    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])

    def invented(_prompt: _Prompt) -> dict[str, Any]:
        return {
            "facts": [
                _decision(
                    "F1",
                    existing=[
                        {
                            "observation_id": "O99",
                            "observation_about": "x",
                            "effect": "changes",
                            "text": "Something else entirely.",
                        }
                    ],
                )
            ]
        }

    report = await _consolidator(engine, _Model(invented)).run(SCOPE)

    assert report.updated == 0
    [observation] = await _observations(engine)
    assert observation.text == "Nate took his turtles for a walk twice."


async def test_a_repeat_adds_evidence_without_rewriting() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)
    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])

    def repeats(prompt: _Prompt) -> dict[str, Any]:
        [oid] = prompt.observations
        return {
            "facts": [
                _decision(
                    "F1",
                    existing=[
                        {
                            "observation_id": oid,
                            "observation_about": "Nate's turtles",
                            "effect": "repeats",
                        }
                    ],
                )
            ]
        }

    _ = await _consolidator(engine, _Model(repeats)).run(SCOPE)

    [observation] = await _observations(engine)
    assert observation.text == "Nate took his turtles for a walk twice."
    assert set(observation.source_fact_ids) == {"walk-1", "walk-2", "walk-3"}


# --- deleting -----------------------------------------------------------------------


async def test_a_delete_retires_a_belief_but_not_the_facts_behind_it() -> None:
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)
    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])

    def retire(prompt: _Prompt) -> dict[str, Any]:
        [oid] = prompt.observations
        return {
            "facts": [_decision("F1", kind="momentary")],
            "deletes": [{"observation_id": oid}],
        }

    report = await _consolidator(engine, _Model(retire)).run(SCOPE)

    assert report.deleted == 1
    assert await _observations(engine) == []
    assert len(await engine.get_facts(SCOPE, ["walk-1", "walk-2", "walk-3"])) == 3


async def test_a_response_that_updates_and_deletes_one_observation_keeps_the_update() -> (
    None
):
    engine = _engine()
    await _two_walks(engine)
    _ = await _consolidator(engine, _Model(_twice)).run(SCOPE)
    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])

    def both(prompt: _Prompt) -> dict[str, Any]:
        answer = _changes("Nate took his turtles for a walk three times.")(prompt)
        [oid] = prompt.observations
        answer["deletes"] = [{"observation_id": oid}]
        return answer

    report = await _consolidator(engine, _Model(both)).run(SCOPE)

    assert (report.updated, report.deleted) == (1, 0)
    [observation] = await _observations(engine)
    assert observation.text == "Nate took his turtles for a walk three times."


async def test_a_merge_moves_the_evidence_to_the_survivor() -> None:
    engine = _engine()
    # Two observations about the same thing, written by two earlier passes.
    _ = await engine.write_facts(
        [
            _walk(1, WALK_1, "t1"),
            _walk(2, WALK_2, "t9"),
            _fact("feed-1", "Nate feeds his turtles lettuce", WALK_1, turns=("t3",)),
            _fact(
                "feed-2", "Nate feeds his turtles lettuce daily", WALK_2, turns=("t4",)
            ),
        ]
    )

    def two_observations(prompt: _Prompt) -> dict[str, Any]:
        return {
            "facts": [
                _decision("F1", new=["Nate walks his turtles."]),
                _decision("F2", same_as="F1"),
                _decision("F3", new=["Nate feeds his turtles lettuce."]),
                _decision("F4", same_as="F3"),
            ]
        }

    _ = await _consolidator(engine, _Model(two_observations)).run(SCOPE)
    before = {o.text: o for o in await _observations(engine)}
    assert set(before) == {"Nate walks his turtles.", "Nate feeds his turtles lettuce."}

    _ = await engine.write_facts([_walk(3, WALK_3, "t20")])

    def merge(prompt: _Prompt) -> dict[str, Any]:
        walks = next(o for o, e in prompt.observations.items() if "walks" in e["text"])
        feeds = next(o for o, e in prompt.observations.items() if "feeds" in e["text"])
        return {
            "facts": [
                _decision(
                    "F1",
                    existing=[
                        {
                            "observation_id": feeds,
                            "observation_about": "Nate's turtles",
                            "effect": "changes",
                            "text": "Nate walks and feeds his turtles.",
                        }
                    ],
                )
            ],
            "deletes": [{"observation_id": walks, "merged_into": feeds}],
        }

    report = await _consolidator(engine, _Model(merge)).run(SCOPE)

    assert (report.updated, report.deleted) == (1, 1)
    [survivor] = await _observations(engine)
    assert survivor.text == "Nate walks and feeds his turtles."
    assert set(survivor.source_fact_ids) == {
        "walk-1",
        "walk-2",
        "feed-1",
        "feed-2",
        "walk-3",
    }


# --- failing ---------------------------------------------------------------------------


class _PoisonedModel(_Model):
    """Cannot answer for a batch that contains the poisoned fact."""

    def __init__(self, poison: str) -> None:
        super().__init__(self._answer_for_all)
        self._poison = poison

    @staticmethod
    def _answer_for_all(prompt: _Prompt) -> dict[str, Any]:
        return {
            "facts": [
                _decision(alias, new=[f"Observed: {text[:24]}"])
                for alias, text in prompt.facts.items()
            ]
        }

    @override
    async def call(self, **kwargs: Any) -> Any:
        user = str(kwargs["messages"][1]["content"])
        self.prompts.append(_Prompt(user))
        if self._poison in user:
            raise json.JSONDecodeError("not json", "", 0)
        return SimpleNamespace(content=self._answer_for_all(_Prompt(user)))


async def test_a_batch_the_model_cannot_answer_is_bisected_down_to_the_bad_fact() -> (
    None
):
    engine = _engine()
    _ = await engine.write_facts(
        [
            _fact("a", "Alpha one", WALK_1, entities=("A",)),
            _fact("b", "Bravo two", WALK_2, entities=("B",)),
            _fact("c", "POISON three", WALK_3, entities=("C",)),
            _fact("d", "Delta four", datetime(2023, 7, 1, tzinfo=UTC), entities=("D",)),
        ]
    )
    model = _PoisonedModel("POISON")
    consolidator = _consolidator(engine, model)

    report = await consolidator.run(SCOPE)

    assert report.failed == 1
    assert report.created == 3
    # The three good facts are read; the poisoned one is left for the next pass.
    pending = await engine.pending_consolidation(SCOPE, limit=10)
    assert [f.fact_id for f in pending] == ["c"]


async def test_a_transport_failure_is_retried_with_backoff_then_gives_up() -> None:
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])
    pauses: list[float] = []

    async def sleep(seconds: float) -> None:
        pauses.append(seconds)

    class _Down(_Model):
        @override
        async def call(self, **kwargs: Any) -> Any:
            self.prompts.append(_Prompt(str(kwargs["messages"][1]["content"])))
            raise ConnectionError("model unavailable")

    model = _Down(lambda _p: {})
    report = await _consolidator(engine, model, sleep=sleep).run(SCOPE)

    assert len(model.prompts) == 3  # upstream's DEFAULT_CONSOLIDATION_MAX_ATTEMPTS
    assert pauses == [1.0, 2.0]
    assert report.failed == 1
    assert [f.fact_id for f in await engine.pending_consolidation(SCOPE, limit=5)] == [
        "walk-1"
    ]


async def test_an_authorisation_failure_is_not_a_batch_failure() -> None:
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])

    class _Forbidden(Exception):
        status_code = 403

    class _Denied(_Model):
        @override
        async def call(self, **kwargs: Any) -> Any:
            raise _Forbidden

    with pytest.raises(_Forbidden):
        _ = await _consolidator(engine, _Denied(lambda _p: {})).run(SCOPE)
    assert len(await engine.pending_consolidation(SCOPE, limit=5)) == 1


# --- scope ---------------------------------------------------------------------------------


async def test_another_users_facts_are_never_read_or_shown() -> None:
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1, "t1")])
    _ = await engine.write_facts(
        [_fact("theirs", "Nate took his turtles for a walk", WALK_2, scope=OTHER)]
    )
    model = _Model(
        lambda p: {"facts": [_decision(a, new=["An observation."]) for a in p.facts]}
    )

    report = await _consolidator(engine, model).run(SCOPE)

    assert report.facts_read == 1
    assert len(model.prompts) == 1
    assert [f.fact_id for f in await engine.pending_consolidation(OTHER, limit=5)] == [
        "theirs"
    ]
    result = await engine.recall(
        RecallQuery(
            query="observation",
            scope=OTHER,
            item_types=frozenset({ItemType.OBSERVATION}),
        )
    )
    assert result.hits == ()
