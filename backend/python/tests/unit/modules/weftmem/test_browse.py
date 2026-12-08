from __future__ import annotations

from datetime import UTC, datetime, timedelta

from app.modules.weftmem import browse
from app.modules.weftmem.browse import MemoryType, StatusFilter
from app.modules.weftmem.models import (
    Fact,
    FactKind,
    FactStatus,
    Role,
    Scope,
    Turn,
)

SCOPE = Scope(org_id="org", user_id="u1")
T0 = datetime(2026, 1, 1, tzinfo=UTC)


def turn(turn_id: str, text: str, *, day: int = 0, speaker: str = "user") -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=SCOPE,
        conversation_id="c1",
        role=Role.USER if speaker == "user" else Role.ASSISTANT,
        speaker=speaker,
        text=text,
        occurred_at=T0 + timedelta(days=day),
    )


def fact(fact_id: str, text: str, **overrides: object) -> Fact:
    fields: dict[str, object] = {
        "fact_id": fact_id,
        "scope": SCOPE,
        "kind": FactKind.WORLD,
        "text": text,
        "created_at": T0,
        "source_turn_ids": ("t1",),
    }
    fields.update(overrides)
    return Fact.model_validate(fields)


def test_stats_counts_what_is_current_and_what_is_not() -> None:
    turns = [turn("t1", "我住在杭州"), turn("t2", "好的", speaker="assistant")]
    facts = [
        fact("f1", "用户住在杭州", entities=("杭州", "用户")),
        fact(
            "f0",
            "用户住在上海",
            status=FactStatus.SUPERSEDED,
            superseded_by="f1",
            entities=("上海",),
        ),
        fact(
            "o1",
            "用户住在杭州",
            kind=FactKind.OBSERVATION,
            source_fact_ids=("f1",),
            entities=("杭州",),
        ),
    ]
    s = browse.stats(turns, facts)
    assert (s.turns, s.facts, s.observations, s.inactive) == (2, 1, 1, 1)
    # A superseded fact's entity is no longer something the memory is about.
    assert s.entities == 2
    assert s.speakers == {"user": 1, "assistant": 1}


def test_stats_of_an_empty_scope_is_zero_not_an_error() -> None:
    s = browse.stats([], [])
    assert (s.turns, s.facts, s.observations, s.entities) == (0, 0, 0, 0)
    assert s.first_date is None
    assert s.last_date is None


def test_memories_are_newest_first_and_paged() -> None:
    turns = [turn(f"t{i}", f"说了第{i}句", day=i) for i in range(5)]
    page = browse.memories(turns, [], limit=2, offset=1)
    assert [i.id for i in page.items] == ["t3", "t2"]
    assert (page.total, page.limit, page.offset) == (5, 2, 1)
    # Stable: the same request gives the same page.
    assert browse.memories(turns, [], limit=2, offset=1) == page


def test_memories_filter_by_type_speaker_entity_and_text() -> None:
    turns = [turn("t1", "我住在杭州"), turn("t2", "你住在杭州", speaker="assistant")]
    facts = [
        fact("f1", "用户住在杭州", entities=("杭州",)),
        fact("f2", "用户养了乌龟", entities=("乌龟",)),
    ]
    only_facts = browse.memories(turns, facts, types=[MemoryType.FACT])
    assert {i.id for i in only_facts.items} == {"f1", "f2"}
    assert [i.id for i in browse.memories(turns, facts, speaker="assistant").items] == [
        "t2"
    ]
    # An entity filter keeps only facts naming it; turns carry no entities.
    assert [i.id for i in browse.memories(turns, facts, entity="杭州").items] == ["f1"]
    assert {i.id for i in browse.memories(turns, facts, query="乌龟").items} == {"f2"}


def test_a_superseded_fact_shows_only_when_asked() -> None:
    old = fact("f0", "用户住在上海", status=FactStatus.SUPERSEDED, superseded_by="f1")
    new = fact("f1", "用户住在杭州")
    current = browse.memories([], [old, new])
    assert [i.id for i in current.items] == ["f1"]
    everything = browse.memories([], [old, new], status=StatusFilter.ALL)
    assert {i.id for i in everything.items} == {"f0", "f1"}


def test_page_size_is_clamped() -> None:
    page = browse.memories([], [], limit=10_000, offset=-5)
    assert page.limit == browse.MAX_PAGE_SIZE
    assert page.offset == 0


def test_a_fact_detail_names_its_turns_and_its_observation() -> None:
    turns = [turn("t1", "我住在杭州")]
    facts = [
        fact("f1", "用户住在杭州"),
        fact(
            "o1", "用户长期住在杭州", kind=FactKind.OBSERVATION, source_fact_ids=("f1",)
        ),
    ]
    found = browse.detail("f1", turns, facts)
    assert found is not None
    assert [s.id for s in found.sources] == ["t1"]
    assert [d.id for d in found.derived] == ["o1"]


def test_an_observation_detail_lists_the_facts_it_rests_on() -> None:
    facts = [
        fact("f1", "用户住在杭州"),
        fact("f2", "用户在杭州工作", created_at=T0 + timedelta(days=1)),
        fact(
            "o1",
            "用户在杭州生活",
            kind=FactKind.OBSERVATION,
            source_fact_ids=("f1", "f2"),
        ),
    ]
    found = browse.detail("o1", [turn("t1", "x")], facts)
    assert found is not None
    # It also keeps the words its facts were read from.
    assert [s.id for s in found.sources if s.type is MemoryType.FACT] == ["f1", "f2"]
    assert found.item.proof_count == 2


def test_a_turn_detail_lists_the_facts_read_from_it() -> None:
    found = browse.detail(
        "t1", [turn("t1", "我住在杭州")], [fact("f1", "用户住在杭州")]
    )
    assert found is not None
    assert [d.id for d in found.derived] == ["f1"]


def test_detail_walks_the_supersession_chain_oldest_first() -> None:
    a = fact("a", "住在北京", status=FactStatus.SUPERSEDED, superseded_by="b")
    b = fact("b", "住在上海", status=FactStatus.SUPERSEDED, superseded_by="c")
    c = fact("c", "住在杭州")
    found = browse.detail("c", [], [c, a, b])
    assert found is not None
    assert [h.id for h in found.history] == ["a", "b"]
    middle = browse.detail("b", [], [a, b, c])
    assert middle is not None
    assert [h.id for h in middle.history] == ["a", "c"]


def test_an_unknown_id_has_no_detail() -> None:
    assert browse.detail("nope", [turn("t1", "x")], [fact("f1", "y")]) is None


def test_entities_count_current_facts_only() -> None:
    facts = [
        fact("f1", "a", entities=("杭州", "用户")),
        fact("f2", "b", entities=("杭州",), created_at=T0 + timedelta(days=3)),
        fact(
            "f0",
            "c",
            status=FactStatus.SUPERSEDED,
            superseded_by="f1",
            entities=("上海",),
        ),
    ]
    found = browse.entities(facts)
    assert [(e.name, e.mention_count) for e in found] == [("杭州", 2), ("用户", 1)]
    assert found[0].first_seen == T0
    assert found[0].last_seen == T0 + timedelta(days=3)
    assert [e.name for e in browse.entities(facts, query="用")] == ["用户"]


def test_graph_links_facts_through_a_shared_entity_as_a_chain() -> None:
    facts = [
        fact("f1", "a", entities=("杭州",), created_at=T0),
        fact("f2", "b", entities=("杭州",), created_at=T0 + timedelta(days=1)),
        fact("f3", "c", entities=("杭州",), created_at=T0 + timedelta(days=2)),
    ]
    g = browse.graph(facts)
    entity_edges = [
        (e.source, e.target, e.entity) for e in g.edges if e.link_type == "entity"
    ]
    # Three facts, one entity: two links, not three.
    assert sorted(entity_edges) == [("f2", "f1", "杭州"), ("f3", "f2", "杭州")]


def test_graph_ties_an_observation_to_its_facts_and_keeps_only_the_newest_nodes() -> (
    None
):
    facts = [
        fact("f1", "a", created_at=T0),
        fact("f2", "b", created_at=T0 + timedelta(days=1)),
        fact(
            "o1",
            "c",
            kind=FactKind.OBSERVATION,
            source_fact_ids=("f1", "f2"),
            created_at=T0 + timedelta(days=2),
        ),
    ]
    g = browse.graph(facts)
    assert {(e.source, e.target) for e in g.edges if e.link_type == "source"} == {
        ("o1", "f1"),
        ("o1", "f2"),
    }
    cut = browse.graph(facts, max_nodes=2)
    assert {n.id for n in cut.nodes} == {"o1", "f2"}
    assert cut.total_nodes == 3
    # An edge never points at a node that was cut.
    ids = {n.id for n in cut.nodes}
    assert all(e.source in ids and e.target in ids for e in cut.edges)
