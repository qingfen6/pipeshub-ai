"""The graph arm of recall: facts about the same people and things as the best matches.

Hindsight's graph arm (`LinkExpansionRetriever`, `engine/memories/pg/link_expansion.py`)
starts from the facts most similar to the query -- the seeds -- and walks out to
the facts that share their entities or are linked to them causally, which is how a
question about "both Nate and Joanna" reaches a fact that mentions only one of them.
This is that arm:

1. seeds: the `GRAPH_SEED_LIMIT` best facts of a similarity channel;
2. entity expansion: every other fact that mentions one of the seeds' entities,
   capped per entity (`link_expansion_per_entity_limit`), scored by how many
   distinct seed entities it shares -- `tanh(count * 0.5)`, upstream's own curve,
   which saturates after four;
3. causal expansion: the facts a seed was caused by, and the facts caused by a
   seed, scored `1.0` (a causal link's weight; upstream stores 1.0 for the ones
   extraction writes);
4. the scores add, so a fact reached two ways outranks one reached one way, and
   the best `limit` go to fusion in that order (`activation`, upstream's name).

Differences, each forced: upstream reads the entity links from a SQL join table
and ranks the seeds by cosine with a floor of 0.3, while a `SearchIndex` has no
floor and an entity is a string here, matched on `entity_key`; the kNN semantic
links are not built (the dense channel already is that arm); and the separate
expansion upstream runs for observations, through their source facts, is not
ported -- an observation is matched on the entities it inherits from its sources.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import TYPE_CHECKING

from app.modules.weftmem.models import ItemType, entity_key
from app.modules.weftmem.ports import IndexHit

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from app.modules.weftmem.models import Fact, Scope
    from app.modules.weftmem.ports import IndexedItem, MemoryStore, SearchIndex

__all__ = ["GRAPH_SEED_LIMIT", "PER_ENTITY_LIMIT", "GraphChannel"]

#: Upstream's `GRAPH_SEED_LIMIT` (`memories/base.py:872`).
GRAPH_SEED_LIMIT = 20

#: Upstream's `DEFAULT_LINK_EXPANSION_PER_ENTITY_LIMIT` (`config.py:2015`).
PER_ENTITY_LIMIT = 200

#: The kinds of record the arm walks: a turn has no entities or causes.
_FACT_LIKE = frozenset({ItemType.FACT, ItemType.OBSERVATION})

#: What a causal link scores: its weight, which is 1.0 for the links extraction
#: writes.
_CAUSAL_SCORE = 1.0


class GraphChannel:
    """A `SearchIndex` that holds nothing of its own: it reads the store for
    entities and links, and a similarity channel for the seeds."""

    def __init__(
        self,
        store: MemoryStore,
        similarity: SearchIndex,
        *,
        seed_limit: int = GRAPH_SEED_LIMIT,
        per_entity_limit: int = PER_ENTITY_LIMIT,
    ) -> None:
        super().__init__()
        self._store = store
        self._similarity = similarity
        self._seed_limit = seed_limit
        self._per_entity_limit = per_entity_limit

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        # Derived from the store on every search: there is nothing to keep.
        del items

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        del scope, item_ids

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        wanted = item_types & _FACT_LIKE
        if limit <= 0 or not query.strip() or not wanted:
            return []
        seed_hits = await self._similarity.search(
            scope,
            query,
            limit=self._seed_limit,
            item_types=wanted,
            as_of=as_of,
        )
        seeds = {
            fact.fact_id: fact
            for fact in await self._store.get_facts(
                scope, [hit.item_id for hit in seed_hits]
            )
            if fact.current_at(as_of)
        }
        if not seeds:
            return []

        entity_scores = await self._entity_scores(scope, seeds, as_of)
        causal_ids = await self._causal_ids(scope, seeds, entity_scores)
        reached = {**entity_scores.facts}
        for fact in causal_ids.facts.values():
            reached.setdefault(fact.fact_id, fact)

        scored = [
            (
                math.tanh(entity_scores.counts.get(fact_id, 0) * 0.5)
                + (_CAUSAL_SCORE if fact_id in causal_ids.ids else 0.0),
                fact,
            )
            for fact_id, fact in reached.items()
            if fact_id not in seeds and fact.item_type in wanted
        ]
        scored.sort(key=lambda pair: (-pair[0], pair[1].fact_id))
        return [
            IndexHit(item_type=fact.item_type, item_id=fact.fact_id, score=score)
            for score, fact in scored[:limit]
            if score > 0
        ]

    async def _entity_scores(
        self, scope: Scope, seeds: dict[str, Fact], as_of: datetime | None
    ) -> _Entity:
        keys = {entity_key(e) for fact in seeds.values() for e in fact.entities}
        if not keys:
            return _Entity({}, {})
        found = await self._store.facts_by_entities(
            scope, keys, per_entity_limit=self._per_entity_limit
        )
        facts: dict[str, Fact] = {}
        counts: dict[str, int] = {}
        for fact in found:
            if fact.fact_id in seeds or not fact.current_at(as_of):
                continue
            shared = {entity_key(e) for e in fact.entities} & keys
            if shared:
                facts[fact.fact_id] = fact
                counts[fact.fact_id] = len(shared)
        return _Entity(facts, counts)

    async def _causal_ids(
        self, scope: Scope, seeds: dict[str, Fact], entity: _Entity
    ) -> _Causal:
        # What a seed was caused by.
        parents = [
            i for fact in seeds.values() for i in fact.caused_by if i not in seeds
        ]
        found = {
            fact.fact_id: fact
            for fact in await self._store.get_facts(scope, list(dict.fromkeys(parents)))
        }
        # What a seed caused, among the facts the entities already reached: the
        # store has no reverse index of causal links to ask.
        for fact in entity.facts.values():
            if set(fact.caused_by) & seeds.keys():
                found[fact.fact_id] = fact
        return _Causal(set(found), found)


@dataclass(frozen=True, slots=True)
class _Entity:
    """Facts reached through shared entities, and how many entities each shares."""

    facts: dict[str, Fact]
    counts: dict[str, int]


@dataclass(frozen=True, slots=True)
class _Causal:
    ids: set[str]
    facts: dict[str, Fact]
