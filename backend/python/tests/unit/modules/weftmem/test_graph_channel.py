"""The graph arm: from the best matches to the facts about the same things.

Seeds come from a similarity channel; the expansion follows shared entities and
causal links, scored the way upstream's `LinkExpansionRetriever` scores them.
"""

from __future__ import annotations

import math
from datetime import UTC, datetime, timedelta

from app.modules.weftmem.adapters.graph_channel import GraphChannel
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
OTHER = Scope(org_id="org", user_id="other")
NOW = datetime(2026, 12, 1, 9, 0, tzinfo=UTC)
FACTS_ONLY = frozenset({ItemType.FACT})


def _fact(
    fact_id: str,
    text: str,
    entities: tuple[str, ...],
    *,
    age_days: int = 0,
    scope: Scope = SCOPE,
    caused_by: tuple[str, ...] = (),
) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        entities=entities,
        valid_from=NOW - timedelta(days=age_days),
        created_at=NOW,
        source_turn_ids=("t1",),
        caused_by=caused_by,
    )


async def _channel(
    *facts: Fact, per_entity_limit: int = 200
) -> tuple[GraphChannel, WeftMemEngine]:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    engine = WeftMemEngine(store, {Channel.LEXICAL: lexical})
    _ = await engine.write_facts(list(facts))
    return GraphChannel(store, lexical, per_entity_limit=per_entity_limit), engine


async def _search(channel: GraphChannel, query: str) -> list[tuple[str, float]]:
    hits = await channel.search(SCOPE, query, limit=20, item_types=FACTS_ONLY)
    return [(hit.item_id, hit.score) for hit in hits]


async def test_a_fact_about_the_same_thing_is_reached_without_sharing_a_word() -> None:
    channel, _ = await _channel(
        _fact("nate", "Nate keeps turtles", ("Nate", "turtles")),
        _fact("joanna", "Joanna also has some", ("Joanna", "turtles")),
        _fact("sushi", "Joanna likes sushi", ("Joanna",)),
        _fact("weather", "The weather is nice", ("weather",)),
    )
    # "Nate" finds one fact; its entities lead to the other fact about turtles.
    found = await _search(channel, "Nate")
    assert [fact_id for fact_id, _ in found] == ["joanna"]


async def test_the_seeds_themselves_are_not_returned() -> None:
    channel, _ = await _channel(
        _fact("nate", "Nate keeps turtles", ("Nate", "turtles")),
    )
    assert await _search(channel, "Nate") == []


async def test_entities_match_on_case_and_whitespace() -> None:
    channel, _ = await _channel(
        _fact("a", "Nate keeps pets", ("Nate", "Mock  Turtle")),
        _fact("b", "Something else entirely", ("mock turtle",)),
    )
    assert [i for i, _ in await _search(channel, "Nate")] == ["b"]


async def test_sharing_more_entities_scores_higher_on_upstreams_curve() -> None:
    channel, _ = await _channel(
        _fact("seed", "Nate keeps turtles in Boston", ("Nate", "turtles", "Boston")),
        _fact("two", "A story", ("turtles", "Boston")),
        _fact("one", "Another story", ("turtles",)),
    )
    found = dict(await _search(channel, "Nate"))
    assert math.isclose(found["two"], math.tanh(2 * 0.5))
    assert math.isclose(found["one"], math.tanh(1 * 0.5))
    assert found["two"] > found["one"]


async def test_one_entity_cannot_flood_the_expansion() -> None:
    channel, _ = await _channel(
        _fact("seed", "Nate keeps turtles", ("Nate", "turtles")),
        _fact("old", "An old turtle story", ("turtles",), age_days=30),
        _fact("mid", "A turtle story", ("turtles",), age_days=10),
        _fact("new", "A new turtle story", ("turtles",), age_days=1),
        per_entity_limit=3,
    )
    # Upstream's per-entity cap, which counts the seed too: the newest three
    # facts about turtles are the seed and the two newer stories.
    assert {i for i, _ in await _search(channel, "Nate")} == {"new", "mid"}


async def test_a_seeds_cause_is_reached_by_the_causal_link() -> None:
    channel, _ = await _channel(
        _fact("job", "Alex lost the job", ("Alex",)),
        _fact("move", "Nate moved to Chicago", ("Nate",), caused_by=("job",)),
    )
    found = dict(await _search(channel, "Chicago"))
    assert found == {"job": 1.0}


async def test_what_a_seed_caused_is_reached_when_an_entity_leads_there() -> None:
    channel, _ = await _channel(
        _fact("job", "Alex lost the job in Boston", ("Alex", "Boston")),
        _fact("move", "Nate moved on", ("Nate", "Boston"), caused_by=("job",)),
    )
    found = dict(await _search(channel, "Alex"))
    # Reached by a shared entity and by the causal link: the scores add.
    assert math.isclose(found["move"], math.tanh(0.5) + 1.0)


async def test_another_users_facts_are_not_walked_to() -> None:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    engine = WeftMemEngine(store, {Channel.LEXICAL: lexical})
    _ = await engine.write_facts(
        [_fact("mine", "Nate keeps turtles", ("Nate", "turtles"))]
    )
    _ = await engine.write_facts(
        [_fact("theirs", "Someone else's turtles", ("turtles",), scope=OTHER)]
    )
    channel = GraphChannel(store, lexical)
    assert await _search(channel, "Nate") == []


async def test_turns_are_not_walked() -> None:
    channel, _ = await _channel(_fact("a", "Nate keeps turtles", ("Nate", "turtles")))
    hits = await channel.search(
        SCOPE, "Nate", limit=5, item_types=frozenset({ItemType.TURN})
    )
    assert hits == []


async def test_the_engine_reports_the_graph_arm_beside_the_others() -> None:
    store = InMemoryMemoryStore()
    lexical = InMemoryLexicalIndex()
    graph = GraphChannel(store, lexical)
    engine = WeftMemEngine(store, {Channel.LEXICAL: lexical, Channel.STRUCTURAL: graph})
    _ = await engine.write_facts(
        [
            _fact("nate", "Nate keeps turtles", ("Nate", "turtles")),
            _fact("joanna", "Joanna also has some", ("Joanna", "turtles")),
        ]
    )

    result = await engine.recall(RecallQuery(query="Nate", scope=SCOPE))

    assert result.candidates[Channel.STRUCTURAL] == 1
    by_id = {hit.item_id: hit for hit in result.hits}
    assert set(by_id) == {"nate", "joanna"}
    assert Channel.STRUCTURAL in by_id["joanna"].ranks
    assert Channel.LEXICAL not in by_id["joanna"].ranks
