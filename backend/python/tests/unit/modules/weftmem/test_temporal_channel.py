"""The temporal arm: the window a query names, the facts that fall in it.

The window reader is Hindsight's (vendored, dateparser underneath); these tests
check that it is wired in, and that the selection around it follows upstream's
`retrieve_temporal_combined_sql`: the overlap rule, the coverage spread over the
window, and the proximity score.
"""

from __future__ import annotations

from datetime import UTC, datetime

import pytest

from app.modules.weftmem.adapters.temporal_channel import (
    Candidate,
    TemporalChannel,
    best_date,
    in_window,
    select_with_temporal_coverage,
    temporal_proximity,
)
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    ItemType,
    RecallQuery,
    Scope,
)

SCOPE = Scope(org_id="org", user_id="user")
CREATED = datetime(2026, 12, 1, tzinfo=UTC)
# "now" for relative dates in the query: a Thursday at the end of May 2023.
# Naive on purpose: upstream's reference date is naive UTC.
REFERENCE = datetime(2023, 5, 25, 12, 0)  # noqa: DTZ001
MAY_START = datetime(2023, 5, 1, tzinfo=UTC)
MAY_END = datetime(2023, 5, 31, 23, 59, 59, tzinfo=UTC)


def _d(month: int, day: int, year: int = 2023) -> datetime:
    return datetime(year, month, day, tzinfo=UTC)


def _fact(
    fact_id: str,
    text: str = "Nate played a tournament",
    *,
    start: datetime | None = None,
    end: datetime | None = None,
    mentioned: datetime | None = None,
) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=SCOPE,
        kind=FactKind.WORLD,
        text=text,
        created_at=CREATED,
        source_turn_ids=("t1",),
        valid_from=start,
        valid_to=end,
        mentioned_at=mentioned,
    )


async def _channel(*facts: Fact) -> TemporalChannel:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    engine = WeftMemEngine(store, {Channel.LEXICAL: lexical})
    _ = await engine.write_facts(list(facts))
    return TemporalChannel(store, lexical, reference_date=lambda: REFERENCE)


async def _ids(channel: TemporalChannel, query: str) -> list[str]:
    hits = await channel.search(
        SCOPE, query, limit=50, item_types=frozenset({ItemType.FACT})
    )
    return [hit.item_id for hit in hits]


# --- which facts fall in the window ------------------------------------------


async def test_only_facts_in_the_named_month_come_back() -> None:
    channel = await _channel(
        _fact("in-may", start=_d(5, 7), end=_d(5, 7)),
        _fact("in-june", start=_d(6, 9), end=_d(6, 9)),
        _fact("last-year", start=_d(5, 7, 2022), end=_d(5, 7, 2022)),
        _fact("undated"),
    )
    assert await _ids(channel, "What did Nate play in May 2023?") == ["in-may"]


async def test_a_chinese_query_names_a_window_too() -> None:
    channel = await _channel(
        _fact("may", "Nate 参加了比赛", start=_d(5, 7), end=_d(5, 7)),
        _fact("june", "Nate 参加了比赛", start=_d(6, 9), end=_d(6, 9)),
    )
    assert await _ids(channel, "2023年5月 Nate 参加了比赛吗") == ["may"]


async def test_a_relative_date_is_counted_from_the_reference() -> None:
    channel = await _channel(
        _fact("friday", start=_d(5, 19), end=_d(5, 19)),
        _fact("thursday", start=_d(5, 18), end=_d(5, 18)),
    )
    assert await _ids(channel, "What did Nate play last Friday?") == ["friday"]


async def test_a_query_without_a_date_has_no_temporal_arm() -> None:
    channel = await _channel(_fact("in-may", start=_d(5, 7), end=_d(5, 7)))
    assert await _ids(channel, "What did Nate play?") == []


async def test_only_facts_are_searched() -> None:
    channel = await _channel(_fact("in-may", start=_d(5, 7), end=_d(5, 7)))
    hits = await channel.search(
        SCOPE,
        "Nate in May 2023",
        limit=10,
        item_types=frozenset({ItemType.TURN}),
    )
    assert hits == []


async def test_another_users_facts_are_not_seen() -> None:
    channel = await _channel(_fact("in-may", start=_d(5, 7), end=_d(5, 7)))
    stranger = Scope(org_id="org", user_id="someone-else")
    hits = await channel.search(
        stranger, "Nate in May 2023", limit=10, item_types=frozenset({ItemType.FACT})
    )
    assert hits == []


async def test_the_channel_holds_nothing_of_its_own() -> None:
    channel = await _channel()
    await channel.upsert([])
    await channel.delete(SCOPE, ["anything"])


# --- upstream's overlap rule --------------------------------------------------


@pytest.mark.parametrize(
    ("fact", "expected"),
    [
        # the occurred range covers the whole window, with neither end inside it
        (_fact("covers", start=_d(4, 1), end=_d(7, 1)), True),
        # the range ends inside the window
        (_fact("ends-in", start=_d(4, 1), end=_d(5, 3)), True),
        # a point inside
        (_fact("start-only", start=_d(5, 10)), True),
        (_fact("end-only", end=_d(5, 10)), True),
        # no occurred dates, but mentioned inside
        (_fact("mentioned", mentioned=_d(5, 20)), True),
        # a range wholly before / after
        (_fact("before", start=_d(3, 1), end=_d(4, 1)), False),
        (_fact("after", start=_d(6, 1), end=_d(7, 1)), False),
        # nothing to place it by
        (_fact("undated"), False),
        # mentioned outside the window
        (_fact("mentioned-out", mentioned=_d(7, 20)), False),
    ],
    ids=lambda value: value.fact_id if isinstance(value, Fact) else str(value),
)
def test_the_overlap_rule(fact: Fact, expected: bool) -> None:
    assert in_window(fact, MAY_START, MAY_END) is expected


# --- scoring -------------------------------------------------------------------


def test_proximity_is_one_at_the_middle_and_zero_at_the_edge() -> None:
    middle = _fact("m", start=_d(5, 16, 2023), end=_d(5, 16, 2023))
    edge = _fact("e", start=MAY_START, end=MAY_START)
    assert temporal_proximity(middle, MAY_START, MAY_END) == pytest.approx(
        1.0, abs=0.04
    )
    assert temporal_proximity(edge, MAY_START, MAY_END) == pytest.approx(0.0, abs=0.01)


def test_a_fact_with_nothing_to_place_it_by_is_neutral() -> None:
    assert temporal_proximity(_fact("u"), MAY_START, MAY_END) == 0.5


def test_a_range_is_scored_at_its_midpoint() -> None:
    ranged = _fact("r", start=_d(5, 1), end=_d(5, 31))
    assert best_date(ranged) == _d(5, 16)
    assert temporal_proximity(ranged, MAY_START, MAY_END) > 0.95


# --- the coverage spread -------------------------------------------------------


def test_coverage_hears_every_slice_of_the_window_before_any_slice_twice() -> None:
    # Twenty strong matches on the first day, five weaker ones at the month's end.
    early = [
        Candidate(_fact(f"early-{n}", start=_d(5, 1), end=_d(5, 1)), 0.9 - n * 0.001)
        for n in range(20)
    ]
    late = [
        Candidate(_fact(f"late-{n}", start=_d(5, 29), end=_d(5, 29)), 0.5 - n * 0.001)
        for n in range(5)
    ]
    pool = [*early, *late]

    chosen = select_with_temporal_coverage(pool, MAY_START, MAY_END, 10, 8)

    ids = [c.fact.fact_id for c in chosen]
    assert len(ids) == 10
    # Plain similarity order would be all "early"; coverage alternates.
    assert ids[:2] == ["early-0", "late-0"]
    assert sum(i.startswith("late") for i in ids) == 5


def test_a_small_pool_is_returned_whole_and_in_order() -> None:
    pool = [Candidate(_fact(f"f{n}", start=_d(5, 2)), 1.0 - n / 10) for n in range(4)]
    chosen = select_with_temporal_coverage(pool, MAY_START, MAY_END, 10, 8)
    assert [c.fact.fact_id for c in chosen] == ["f0", "f1", "f2", "f3"]


def test_one_slice_collapses_to_similarity_order() -> None:
    pool = [
        Candidate(_fact(f"f{n}", start=_d(5, 2)), similarity)
        for n, similarity in enumerate([0.2, 0.9, 0.5, 0.7])
    ]
    chosen = select_with_temporal_coverage(pool, MAY_START, MAY_END, 3, 8)
    assert [c.fact.fact_id for c in chosen] == ["f1", "f3", "f2"]


# --- inside the engine ----------------------------------------------------------


async def test_the_engine_reports_the_temporal_arm_beside_the_others() -> None:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    temporal = TemporalChannel(store, lexical, reference_date=lambda: REFERENCE)
    engine = WeftMemEngine(
        store, {Channel.LEXICAL: lexical, Channel.TEMPORAL: temporal}
    )
    _ = await engine.write_facts(
        [
            _fact("in-may", "Nate played a tournament", start=_d(5, 7), end=_d(5, 7)),
            _fact("in-june", "Nate played a tournament", start=_d(6, 9), end=_d(6, 9)),
        ]
    )

    dated = await engine.recall(
        RecallQuery(query="Nate tournament in May 2023", scope=SCOPE)
    )
    assert dated.candidates[Channel.TEMPORAL] == 1
    assert dated.hits[0].item_id == "in-may"
    assert dated.hits[0].ranks[Channel.TEMPORAL] == 1

    undated = await engine.recall(RecallQuery(query="Nate tournament", scope=SCOPE))
    assert undated.candidates[Channel.TEMPORAL] == 0
