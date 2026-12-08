"""Read-only views of what one scope has stored, for a person to look at.

The shapes follow the Hindsight control plane's bank pages, whose API this
module stands in for (WeftMem does not run Hindsight's server or PostgreSQL):

  ``stats``     <- ``GET /v1/default/banks/{bank_id}/stats``
  ``memories``  <- ``.../memories/list``  (``items``, ``total``, ``limit``,
                   ``offset``; a type filter and a text query)
  ``entities``  <- ``.../entities``       (``mention_count``, ``first_seen``,
                   ``last_seen``)
  ``graph``     <- ``.../graph``          (memory units as nodes, typed links
                   with a weight as edges)

Everything here is a pure function of one scope's turns and facts, as
``MemoryStore.owned`` returns them. Nothing is written, nothing crosses a
scope, and nothing is ranked by a model: the text query is a plain substring
match, because a viewer must show what is stored, not what is similar.

Where this departs from upstream: upstream links two memories that share an
entity. A person's own name is in nearly every fact, which would draw every
fact against every other, so each entity here links a fact only to the one
before it in time (a chain). The edge still says which entity joins them.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from datetime import datetime  # noqa: TC003 - pydantic reads it at runtime
from enum import StrEnum
from typing import TYPE_CHECKING

from pydantic import BaseModel, ConfigDict

from app.modules.weftmem.models import Fact, FactKind, FactStatus, Turn

if TYPE_CHECKING:
    from collections.abc import Sequence

#: Page size ceiling; a viewer never needs more than this in one response.
MAX_PAGE_SIZE = 200
#: Graph size ceiling: the newest nodes win. A hairball is no help to anyone.
MAX_GRAPH_NODES = 300


class MemoryType(StrEnum):
    """What a row is: the verbatim words, or what was read out of them."""

    TURN = "turn"
    FACT = "fact"
    OBSERVATION = "observation"


class StatusFilter(StrEnum):
    #: Facts that still hold: active, or flagged as conflicting.
    CURRENT = "current"
    #: Every status, including superseded and retracted versions.
    ALL = "all"


class _View(BaseModel):
    model_config = ConfigDict(frozen=True)


class MemoryItem(_View):
    id: str
    type: MemoryType
    text: str
    speaker: str | None = None
    #: When it happened (turn time; a fact's mention time, else its creation).
    date: datetime
    status: str | None = None
    entities: tuple[str, ...] = ()
    #: Observations: how many facts it was consolidated from.
    proof_count: int | None = None
    suspicious: bool = False
    conversation_id: str | None = None


class MemoryPage(_View):
    items: list[MemoryItem]
    total: int
    limit: int
    offset: int


class MemoryDetail(_View):
    item: MemoryItem
    #: What this was read from: a fact's turns, an observation's facts.
    sources: list[MemoryItem]
    #: What was read out of this: a turn's facts, a fact's observations.
    derived: list[MemoryItem]
    #: Other versions of the same fact, oldest first (when it was superseded).
    history: list[MemoryItem]


class BankStats(_View):
    turns: int
    facts: int
    observations: int
    #: Facts no longer current (superseded or retracted).
    inactive: int
    entities: int
    speakers: dict[str, int]
    first_date: datetime | None
    last_date: datetime | None


class EntityItem(_View):
    name: str
    mention_count: int
    first_seen: datetime | None
    last_seen: datetime | None


class GraphNode(_View):
    id: str
    type: MemoryType
    label: str
    date: datetime


class GraphEdge(_View):
    source: str
    target: str
    #: ``entity`` (shares one), ``source`` (an observation and a fact it rests
    #: on) or ``caused_by`` (Hindsight's backward-looking relation).
    link_type: str
    #: The entity that joins two facts; empty for the other link types.
    entity: str | None = None
    weight: float = 1.0


class GraphData(_View):
    nodes: list[GraphNode]
    edges: list[GraphEdge]
    #: Memories in the scope before the node ceiling was applied.
    total_nodes: int


def _fact_date(fact: Fact) -> datetime:
    return fact.mentioned_at or fact.valid_from or fact.created_at


def _fact_type(fact: Fact) -> MemoryType:
    return (
        MemoryType.OBSERVATION if fact.kind is FactKind.OBSERVATION else MemoryType.FACT
    )


def turn_item(turn: Turn) -> MemoryItem:
    return MemoryItem(
        id=turn.turn_id,
        type=MemoryType.TURN,
        text=turn.text,
        speaker=turn.speaker,
        date=turn.occurred_at,
        conversation_id=turn.conversation_id,
    )


def fact_item(fact: Fact) -> MemoryItem:
    return MemoryItem(
        id=fact.fact_id,
        type=_fact_type(fact),
        text=fact.text,
        speaker=fact.speaker,
        date=_fact_date(fact),
        status=fact.status.value,
        entities=fact.entities,
        proof_count=(
            len(fact.source_fact_ids) if fact.kind is FactKind.OBSERVATION else None
        ),
        suspicious=fact.suspicious,
    )


def _is_current(fact: Fact) -> bool:
    return fact.status in (FactStatus.ACTIVE, FactStatus.CONFLICTED)


def stats(turns: Sequence[Turn], facts: Sequence[Fact]) -> BankStats:
    current = [f for f in facts if _is_current(f)]
    dates = [t.occurred_at for t in turns] + [_fact_date(f) for f in facts]
    return BankStats(
        turns=len(turns),
        facts=sum(1 for f in current if f.kind is not FactKind.OBSERVATION),
        observations=sum(1 for f in current if f.kind is FactKind.OBSERVATION),
        inactive=len(facts) - len(current),
        entities=len({name for f in current for name in f.entities}),
        speakers=dict(Counter(t.speaker for t in turns).most_common()),
        first_date=min(dates, default=None),
        last_date=max(dates, default=None),
    )


def memories(
    turns: Sequence[Turn],
    facts: Sequence[Fact],
    *,
    types: Sequence[MemoryType] | None = None,
    speaker: str | None = None,
    entity: str | None = None,
    query: str | None = None,
    status: StatusFilter = StatusFilter.CURRENT,
    limit: int = 50,
    offset: int = 0,
) -> MemoryPage:
    """One page of what is stored, newest first.

    ``entity`` keeps only facts that name it exactly (case-insensitively);
    turns carry no entities, so it excludes them. ``query`` is a substring of
    the text or of an entity name, again case-insensitively.
    """
    limit = max(1, min(limit, MAX_PAGE_SIZE))
    offset = max(0, offset)
    wanted = set(types) if types else set(MemoryType)

    rows: list[MemoryItem] = []
    if MemoryType.TURN in wanted and entity is None:
        rows.extend(turn_item(t) for t in turns)
    rows.extend(
        fact_item(f)
        for f in facts
        if _fact_type(f) in wanted and (status is StatusFilter.ALL or _is_current(f))
    )
    if speaker:
        rows = [r for r in rows if r.speaker == speaker]
    if entity:
        key = entity.casefold()
        rows = [r for r in rows if any(e.casefold() == key for e in r.entities)]
    if query:
        needle = query.casefold()
        rows = [
            r
            for r in rows
            if needle in r.text.casefold()
            or any(needle in e.casefold() for e in r.entities)
        ]
    rows.sort(key=lambda r: (r.date, r.id), reverse=True)
    return MemoryPage(
        items=rows[offset : offset + limit], total=len(rows), limit=limit, offset=offset
    )


def detail(
    memory_id: str, turns: Sequence[Turn], facts: Sequence[Fact]
) -> MemoryDetail | None:
    """One memory with where it came from and what came from it, or None when
    the scope has no such memory (a different scope's id looks the same)."""
    turns_by_id = {t.turn_id: t for t in turns}
    facts_by_id = {f.fact_id: f for f in facts}

    turn = turns_by_id.get(memory_id)
    if turn is not None:
        derived = [fact_item(f) for f in facts if memory_id in f.source_turn_ids]
        return MemoryDetail(
            item=turn_item(turn),
            sources=[],
            derived=sorted(derived, key=lambda r: r.date),
            history=[],
        )

    fact = facts_by_id.get(memory_id)
    if fact is None:
        return None
    sources = [
        turn_item(turns_by_id[i]) for i in fact.source_turn_ids if i in turns_by_id
    ] + [fact_item(facts_by_id[i]) for i in fact.source_fact_ids if i in facts_by_id]
    derived = [fact_item(f) for f in facts if memory_id in f.source_fact_ids]
    # A fact and the versions that replaced it share a chain of ``superseded_by``.
    chain = _version_chain(fact, facts_by_id)
    history = [fact_item(f) for f in chain if f.fact_id != memory_id]
    return MemoryDetail(
        item=fact_item(fact),
        sources=sorted(sources, key=lambda r: r.date),
        derived=sorted(derived, key=lambda r: r.date),
        history=history,
    )


def _version_chain(fact: Fact, facts_by_id: dict[str, Fact]) -> list[Fact]:
    """The fact's whole supersession chain, oldest first."""
    previous: dict[str, Fact] = {
        f.superseded_by: f for f in facts_by_id.values() if f.superseded_by
    }
    head = fact
    seen = {head.fact_id}
    while head.fact_id in previous and previous[head.fact_id].fact_id not in seen:
        head = previous[head.fact_id]
        seen.add(head.fact_id)
    chain = [head]
    while chain[-1].superseded_by and chain[-1].superseded_by in facts_by_id:
        nxt = facts_by_id[chain[-1].superseded_by]
        if nxt.fact_id in {f.fact_id for f in chain}:
            break
        chain.append(nxt)
    return chain if len(chain) > 1 else []


def entities(facts: Sequence[Fact], *, query: str | None = None) -> list[EntityItem]:
    """Who and what the current facts are about, most mentioned first."""
    counts: Counter[str] = Counter()
    seen: dict[str, list[datetime]] = defaultdict(list)
    for fact in facts:
        if not _is_current(fact):
            continue
        for name in set(fact.entities):
            counts[name] += 1
            seen[name].append(_fact_date(fact))
    needle = query.casefold() if query else None
    return [
        EntityItem(
            name=name,
            mention_count=count,
            first_seen=min(seen[name]),
            last_seen=max(seen[name]),
        )
        for name, count in counts.most_common()
        if needle is None or needle in name.casefold()
    ]


def graph(facts: Sequence[Fact], *, max_nodes: int = MAX_GRAPH_NODES) -> GraphData:
    """The newest current facts and observations, and how they are linked."""
    current = sorted(
        (f for f in facts if _is_current(f)),
        key=lambda f: (_fact_date(f), f.fact_id),
        reverse=True,
    )
    kept = current[: max(1, max_nodes)]
    ids = {f.fact_id for f in kept}
    edges: list[GraphEdge] = []

    for fact in kept:
        edges.extend(
            GraphEdge(source=fact.fact_id, target=i, link_type="source")
            for i in fact.source_fact_ids
            if i in ids
        )
        edges.extend(
            GraphEdge(source=fact.fact_id, target=i, link_type="caused_by")
            for i in fact.caused_by
            if i in ids
        )

    # Entity links, chained in time (see the module docstring).
    by_entity: dict[str, list[Fact]] = defaultdict(list)
    for fact in kept:
        if fact.kind is FactKind.OBSERVATION:
            continue
        for name in set(fact.entities):
            by_entity[name].append(fact)
    for name, group in by_entity.items():
        group.sort(key=lambda f: (_fact_date(f), f.fact_id))
        edges.extend(
            GraphEdge(
                source=newer.fact_id,
                target=older.fact_id,
                link_type="entity",
                entity=name,
            )
            for older, newer in zip(group, group[1:], strict=False)
        )

    return GraphData(
        nodes=[
            GraphNode(
                id=f.fact_id,
                type=_fact_type(f),
                label=f.text[:120],
                date=_fact_date(f),
            )
            for f in kept
        ],
        edges=edges,
        total_nodes=len(current),
    )
