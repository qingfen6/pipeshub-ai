# pyright: reportPrivateUsage=false
"""Fold repeated facts about one entity into a summary fact.

Extraction is per session, so "Nate took his turtles for a walk" arrives as two
separate sentences from two sessions and no fact says "twice". This module
adds that missing layer on top of what extraction wrote, using Hindsight's
consolidation decision code (``vendor/hindsight/consolidation``):

1. Code blocks the facts by shared entity. "Same entity" is a lookup, not a
   judgement, and it keeps every model call small. An entity that nearly every
   fact mentions (the two speakers) says nothing about which facts belong
   together, so oversized blocks are skipped.
2. The model decides "same predicate" inside one block. The vendored prompt and
   answer schema are used as they are, with a mission that asks for counts.
   ``to_actions`` turns the answers into creates; a create that cites two or
   more facts is a group of repeats.
3. Each group becomes one new `Fact`. The sources are never touched: a summary
   does not replace the statements it was built from. Superseding them would
   take them out of recall (`Fact.current_at` ranks only active versions), and
   the exact wording of an original is often what a question asks about.

Nothing here writes to a store; the caller writes what `consolidate` returns.
"""

from __future__ import annotations

import asyncio
import logging
import uuid
from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from app.modules.weftmem.models import Fact, FactKind, FactStatus, Scope
from app.modules.weftmem.vendor.hindsight.consolidation.consolidator import (
    _aggregate_source_fields,
    _build_fact_response_model,
    _call_with_one_reask,
    _prompt_time,
)
from app.modules.weftmem.vendor.hindsight.consolidation.prompts import (
    build_consolidation_input,
    build_consolidation_system_prompt,
)
from app.modules.weftmem.vendor.hindsight.consolidation.triage import fact_sentence

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.vendor.hindsight.llm_interface import LLMInterface

__all__ = [
    "AGGREGATE_PREDICATE",
    "FactConsolidator",
    "candidate_blocks",
]

logger = logging.getLogger(__name__)

#: Marks a fact written by this module. Facts carrying it are never fed back in,
#: so running the consolidation twice cannot summarise its own summaries.
AGGREGATE_PREDICATE = "aggregate"

# Fixed, so the same group of sources always gets the same id and a re-run
# replaces the summary instead of adding a second one.
_AGGREGATE_NAMESPACE = uuid.UUID("3d7e2a1c-9b4f-5e68-a1c3-7f20d84b6e19")

#: The vendored prompt treats "a command run again, a second visit" as separate
#: events and forbids calculating. That is the opposite of what is wanted here,
#: and the prompt says the mission wins when the two conflict, so the mission
#: states the exception instead of the prompt being edited.
MISSION = (
    "Count repeats. The facts are about the same people and topics. When two or "
    "more facts say the same kind of thing about the same subject (an activity "
    "done again, one attribute stated twice, members of one group mentioned "
    "separately), write ONE observation for that subject and that kind of "
    "thing: state how many times it happened or list every member, with dates "
    "when the facts give them. Put that sentence in `new` of the first such "
    "fact and set `same_as_fact` of each later one to it. Count only what the "
    "facts say, and count one occurrence once even when two facts retell it. "
    "A different subject or a different kind of thing stays separate."
)

DEFAULT_MIN_GROUP_SIZE = 2
#: Above this a shared entity names the conversation, not a topic.
DEFAULT_MAX_BLOCK_SIZE = 30
DEFAULT_CONCURRENCY = 4


def _event_key(fact: Fact) -> tuple[datetime, str]:
    # Oldest first: the prompt tells the model the later fact is the current one.
    return (fact.valid_from or fact.created_at, fact.fact_id)


def candidate_blocks(
    facts: Sequence[Fact],
    *,
    min_size: int = DEFAULT_MIN_GROUP_SIZE,
    max_size: int = DEFAULT_MAX_BLOCK_SIZE,
) -> list[list[Fact]]:
    """Blocks of facts that share an entity, each worth one model call.

    A block smaller than `min_size` cannot hold a repeat, and one larger than
    `max_size` is an entity every fact mentions. Two entities that cover the
    same facts ("coconut milk", "coconut milk ice cream") yield one block.
    """
    by_entity: dict[str, dict[str, Fact]] = {}
    for fact in facts:
        for entity in fact.entities:
            key = entity.strip().casefold()
            if key:
                by_entity.setdefault(key, {})[fact.fact_id] = fact
    seen: set[frozenset[str]] = set()
    blocks: list[list[Fact]] = []
    for key in sorted(by_entity):
        members = by_entity[key]
        if not min_size <= len(members) <= max_size:
            continue
        ids = frozenset(members)
        if ids in seen:
            continue
        seen.add(ids)
        blocks.append(sorted(members.values(), key=_event_key))
    return blocks


@dataclass(frozen=True, slots=True)
class _Group:
    sentence: str
    sources: tuple[Fact, ...]


class FactConsolidator:
    def __init__(
        self,
        llm: LLMInterface,
        *,
        min_group_size: int = DEFAULT_MIN_GROUP_SIZE,
        max_block_size: int = DEFAULT_MAX_BLOCK_SIZE,
        concurrency: int = DEFAULT_CONCURRENCY,
        now: datetime | None = None,
    ) -> None:
        super().__init__()
        self._llm = llm
        self._min_group_size = min_group_size
        self._max_block_size = max_block_size
        self._concurrency = max(concurrency, 1)
        # Injectable only so tests can assert on a stable created_at.
        self._created_at = now or datetime.now(UTC)

    async def consolidate(self, facts: Sequence[Fact]) -> list[Fact]:
        """Summary facts for the repeats among `facts` (one scope, as in
        `write_facts`). The inputs are not modified and not returned.

        A block whose call fails is logged and skipped, so one bad answer does
        not cost the rest. If every call fails the error is raised: an empty
        result would look like a conversation with nothing repeated.
        """
        if not facts:
            return []
        scope = facts[0].scope
        if any(f.scope != scope for f in facts):
            raise ValueError("all facts in one consolidation must share a scope")
        current = [
            f
            for f in facts
            if f.status is FactStatus.ACTIVE and f.predicate != AGGREGATE_PREDICATE
        ]
        blocks = candidate_blocks(
            current, min_size=self._min_group_size, max_size=self._max_block_size
        )
        if not blocks:
            return []
        gate = asyncio.Semaphore(self._concurrency)

        async def one(block: list[Fact]) -> list[_Group]:
            async with gate:
                return await self._decide_block(block)

        outcomes = await asyncio.gather(
            *(one(block) for block in blocks), return_exceptions=True
        )
        groups: dict[frozenset[str], _Group] = {}
        failures: list[Exception] = []
        for outcome in outcomes:
            if isinstance(outcome, BaseException):
                if not isinstance(outcome, Exception):
                    raise outcome  # cancellation is not a block fault
                logger.warning("weftmem consolidation block failed: %r", outcome)
                failures.append(outcome)
                continue
            for group in outcome:
                _ = groups.setdefault(
                    frozenset(f.fact_id for f in group.sources), group
                )
        if failures and len(failures) == len(blocks):
            raise failures[0]
        return [
            self._aggregate(scope, group)
            for group in sorted(
                groups.values(), key=lambda g: _event_key(g.sources[0])
            )
        ]

    async def _decide_block(self, block: Sequence[Fact]) -> list[_Group]:
        ordered = sorted(block, key=_event_key)
        alias = {f.fact_id: f"F{i}" for i, f in enumerate(ordered, 1)}
        real_id = {short: real for real, short in alias.items()}
        by_id = {f.fact_id: f for f in ordered}
        system_prompt = build_consolidation_system_prompt()
        user_content = build_consolidation_input(
            facts_text="\n".join(_fact_line(f, alias[f.fact_id]) for f in ordered),
            observations_text="[]",
            observations_mission=MISSION,
            timezone_name="UTC",
        )
        response_model = _build_fact_response_model(list(alias.values()))
        answer = await _call_with_one_reask(
            self._llm,
            {
                "messages": [
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_content},
                ],
                "response_format": response_model,
                "temperature": 0.0,
                "scope": "consolidation",
            },
            response_model,
        )
        # There are no existing observations to compare with, so no fact is
        # "older news" and the notes that map would feed are never written.
        actions = answer.with_real_ids(real_id).to_actions(
            {},
            {f.fact_id: fact_sentence({"text": f.text}) for f in ordered},
            lambda _fact_id, _observation_id: False,
            lambda _fact_id, _observation_id: False,
        )
        groups: list[_Group] = []
        for create in actions.creates:
            # The model may cite an id it invented; only this block's facts count.
            cited = list(dict.fromkeys(i for i in create.source_fact_ids if i in by_id))
            if len(cited) >= self._min_group_size and create.text.strip():
                groups.append(_Group(create.text.strip(), tuple(by_id[i] for i in cited)))
        return groups

    def _aggregate(self, scope: Scope, group: _Group) -> Fact:
        sources = sorted(group.sources, key=_event_key)
        # A point event may carry only a start, so its end is the same day, the
        # rule the vendored aggregation applies to occurred_start/occurred_end.
        bounds = _aggregate_source_fields(
            [
                {
                    "occurred_start": f.valid_from,
                    "occurred_end": f.valid_to or f.valid_from,
                }
                for f in sources
            ],
            tags=[],
        )
        # Sources are oldest first, so the first spelling met is the earliest one.
        spelled: dict[str, str] = {}
        for f in sources:
            for e in f.entities:
                if e.strip():
                    _ = spelled.setdefault(e.strip().casefold(), e.strip())
        entities = tuple(spelled.values())
        dates = sorted({f.valid_from.date().isoformat() for f in sources if f.valid_from})
        # The leading words keep the summary from sharing its first 80 characters
        # with a source it quotes, which recall would treat as a duplicate.
        text = f"Summary of {len(sources)} related facts: {group.sentence}"
        if dates:
            text += f" | When: {'; '.join(dates)}"
        if entities:
            text += f" | Involving: {', '.join(entities)}"
        ids = "|".join(sorted(f.fact_id for f in sources))
        owner = f"{scope.org_id}/{scope.user_id}/{scope.agent_id}"
        return Fact(
            fact_id=str(uuid.uuid5(_AGGREGATE_NAMESPACE, f"{owner}/{ids}")),
            scope=scope,
            kind=(
                FactKind.EXPERIENCE
                if all(f.kind is FactKind.EXPERIENCE for f in sources)
                else FactKind.WORLD
            ),
            text=text,
            predicate=AGGREGATE_PREDICATE,
            entities=entities,
            valid_from=bounds.occurred_start,
            valid_to=bounds.occurred_end,
            created_at=self._created_at,
            source_turn_ids=tuple(
                dict.fromkeys(t for f in sources for t in f.source_turn_ids)
            ),
        )


def _fact_line(fact: Fact, alias: str) -> str:
    times = [
        f"{key}={shown}"
        for key, shown in (
            ("occurred_start", _prompt_time(fact.valid_from)),
            ("occurred_end", _prompt_time(fact.valid_to)),
        )
        if shown
    ]
    suffix = f" ({', '.join(times)})" if times else ""
    return f"[{alias}] {fact.text}{suffix}"
