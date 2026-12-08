"""Neo4jMemoryStore against a local graph double.

``tests/support/fake_entity_graph.py`` cannot stand in: it has no
``update_node_fields_if_match`` (the compare-and-set the close depends on),
its ``get_nodes_by_field_in`` asserts ``field_name == "id"`` and ignores
``transaction``, and its ``get_nodes_by_filters`` only answers the taxonomy
collections. Changing that shared double would move every entity-resolution
test, so the few methods this adapter calls live here instead.
"""

from __future__ import annotations

import asyncio
import json
from datetime import UTC, datetime, timedelta
from typing import Any, cast

import pytest

from app.modules.weftmem.adapters.neo4j_store import (
    FACTS,
    INGEST_JOBS,
    TURNS,
    Neo4jMemoryStore,
)
from app.modules.weftmem.models import (
    Fact,
    FactKind,
    FactStatus,
    IngestJob,
    Role,
    Scope,
    Turn,
)
from app.modules.weftmem.ports import OwnershipError

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
AGENT_A = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
AGENT_B = Scope(org_id="org-1", user_id="user-1", agent_id="agent-b")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


class MemoryGraph:
    """The provider methods ``Neo4jMemoryStore`` actually calls."""

    def __init__(self) -> None:
        self.nodes: dict[tuple[str, str], dict[str, Any]] = {}
        # The second close of one fact must lose, whatever order the awaits run.
        self._locks: dict[tuple[str, str], asyncio.Lock] = {}

    async def batch_upsert_nodes(
        self,
        nodes: list[dict[str, Any]],
        collection: str,
        transaction: str | None = None,
    ) -> bool | None:
        for node in nodes:
            self.nodes[(collection, node["id"])] = _as_neo4j_properties(node)
        return True

    async def ensure_nodes(
        self,
        nodes: list[dict[str, Any]],
        collection: str,
        transaction: str | None = None,
    ) -> None:
        for node in nodes:
            self.nodes.setdefault((collection, node["id"]), dict(node))

    async def delete_nodes(
        self, keys: list[str], collection: str, transaction: str | None = None
    ) -> bool:
        for key in keys:
            self.nodes.pop((collection, key), None)
        return True

    async def get_nodes_by_field_in(
        self,
        collection: str,
        field_name: str,
        field_values: list[Any],
        return_fields: list[str] | None = None,
        transaction: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]:
        wanted = set(field_values)
        return [
            dict(node)
            for (coll, _), node in self.nodes.items()
            if coll == collection and node.get(field_name) in wanted
        ]

    async def get_nodes_by_filters(
        self,
        collection: str,
        filters: dict[str, Any],
        return_fields: list[str] | None = None,
        transaction: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]:
        return [
            dict(node)
            for (coll, _), node in self.nodes.items()
            if coll == collection
            and all(node.get(field) == value for field, value in filters.items())
        ]

    async def update_node_fields_if_match(
        self,
        key: str,
        collection: str,
        updates: dict[str, Any],
        expected: dict[str, Any],
        transaction: str | None = None,
    ) -> bool:
        lock = self._locks.setdefault((collection, key), asyncio.Lock())
        async with lock:
            node = self.nodes.get((collection, key))
            if node is None or any(
                node.get(field) != value for field, value in expected.items()
            ):
                return False
            node.update(updates)
            return True


def _as_neo4j_properties(node: dict[str, Any]) -> dict[str, Any]:
    # Mirrors Neo4jProvider._arango_to_neo4j_node: a property cannot be a map or
    # a list holding a map or list, so the provider stores those as JSON text.
    stored = dict(node)
    for key, value in node.items():
        if isinstance(value, dict) or (
            isinstance(value, list)
            and any(
                isinstance(item, (dict, list)) for item in cast("list[object]", value)
            )
        ):
            stored[key] = json.dumps(value, default=str)
    return stored


def store() -> tuple[Neo4jMemoryStore, MemoryGraph]:
    graph = MemoryGraph()
    return Neo4jMemoryStore(graph), graph  # type: ignore[arg-type]


def turn(turn_id: str, scope: Scope = SCOPE, text: str = "hello") -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="c1",
        role=Role.USER,
        speaker="Ann",
        text=text,
        occurred_at=NOW,
    )


def fact(fact_id: str, scope: Scope = SCOPE, **overrides: object) -> Fact:
    base: dict[str, object] = {
        "fact_id": fact_id,
        "scope": scope,
        "kind": FactKind.WORLD,
        "text": f"{fact_id} text",
        "created_at": NOW,
        "source_turn_ids": ("t1",),
    }
    base.update(overrides)
    return Fact(**base)  # type: ignore[arg-type]


async def test_put_and_get_roundtrip_keeps_request_order() -> None:
    memory, _graph = store()
    await memory.put_turns(
        [turn("t1", text="one"), turn("t2", text="two"), turn("t3", text="three")]
    )
    await memory.put_fact(fact("f1"))
    await memory.put_fact(fact("f2", speaker="Ann", entities=("Ann",), suspicious=True))

    turns = await memory.get_turns(SCOPE, ["t3", "missing", "t1", "t3"])
    assert [item.turn_id for item in turns] == ["t3", "t1"]
    assert turns[0].text == "three"
    assert turns[0].occurred_at == NOW

    facts = await memory.get_facts(SCOPE, ["f2", "nope", "f1"])
    assert [item.fact_id for item in facts] == ["f2", "f1"]
    assert facts[0].entities == ("Ann",)
    assert facts[0].suspicious is True

    # Re-sending the same id replaces, it does not duplicate.
    await memory.put_turns([turn("t1", text="rewritten")])
    reread = await memory.get_turns(SCOPE, ["t1"])
    assert [item.text for item in reread] == ["rewritten"]


def ingest_job(job_id: str, scope: Scope = SCOPE, **overrides: object) -> IngestJob:
    base: dict[str, object] = {
        "job_id": job_id,
        "scope": scope,
        "turn_ids": ("t1",),
        "document_id": "turn:t1",
        "created_at": NOW,
        "updated_at": NOW,
    }
    base.update(overrides)
    return IngestJob(**base)  # type: ignore[arg-type]


async def test_an_ingest_job_survives_the_providers_property_rules() -> None:
    memory, graph = store()
    await memory.put_ingest_job(ingest_job("j1", AGENT_A))

    # Scope is flat; a nested map would come back from Neo4j as a JSON string.
    stored = graph.nodes[(INGEST_JOBS, "j1")]
    assert "scope" not in stored
    assert (stored["org_id"], stored["user_id"], stored["agent_id"]) == (
        "org-1",
        "user-1",
        "agent-a",
    )

    job = await memory.get_ingest_job(AGENT_A, "j1")
    assert job is not None
    assert job.scope == AGENT_A
    assert job.turn_ids == ("t1",)
    assert [
        item.job_id for item in await memory.pending_ingest_jobs(SCOPE, limit=5)
    ] == ["j1"]


async def test_an_ingest_job_moves_through_failed_to_completed() -> None:
    memory, _graph = store()
    first = ingest_job("j1")
    await memory.put_ingest_job(first)

    failed = first.model_copy(
        update={"status": "failed", "attempts": 1, "error": "Boom"}
    )
    await memory.update_ingest_job(failed)
    stored = await memory.get_ingest_job(SCOPE, "j1")
    assert stored is not None
    assert (stored.status, stored.attempts, stored.error) == ("failed", 1, "Boom")
    assert [
        item.job_id for item in await memory.pending_ingest_jobs(SCOPE, limit=5)
    ] == ["j1"]

    done = failed.model_copy(
        update={"status": "completed", "attempts": 2, "error": None}
    )
    await memory.update_ingest_job(done)
    assert await memory.pending_ingest_jobs(SCOPE, limit=5) == []

    # A completed job is final: a late write cannot reopen it.
    await memory.update_ingest_job(failed)
    stored = await memory.get_ingest_job(SCOPE, "j1")
    assert stored is not None
    assert stored.status == "completed"


async def test_an_ingest_job_is_invisible_to_another_user() -> None:
    memory, _graph = store()
    await memory.put_ingest_job(ingest_job("j1"))

    assert await memory.get_ingest_job(OTHER_USER, "j1") is None
    assert await memory.pending_ingest_jobs(OTHER_USER, limit=5) == []


async def test_reusing_an_id_across_scopes_is_refused() -> None:
    memory, graph = store()
    await memory.put_turns([turn("t1")])
    await memory.put_fact(fact("f1"))

    with pytest.raises(OwnershipError):
        await memory.put_turns([turn("t1", scope=OTHER_USER)])
    with pytest.raises(OwnershipError):
        await memory.put_fact(fact("f1", scope=OTHER_USER))

    # The refused batch writes nothing, including its other records.
    with pytest.raises(OwnershipError):
        await memory.put_turns(
            [turn("t9", scope=OTHER_USER), turn("t1", scope=OTHER_USER)]
        )
    assert (TURNS, "t9") not in graph.nodes
    assert graph.nodes[(TURNS, "t1")]["user_id"] == "user-1"
    assert graph.nodes[(FACTS, "f1")]["user_id"] == "user-1"


async def test_supersede_closes_the_old_version_and_records_predecessors() -> None:
    memory, graph = store()
    await memory.put_fact(fact("f1", valid_from=NOW))
    successor = fact(
        "f2", created_at=NOW + timedelta(days=1), valid_from=NOW + timedelta(hours=1)
    )

    await memory.supersede(SCOPE, "f1", successor)

    closed = graph.nodes[(FACTS, "f1")]
    assert closed["status"] == FactStatus.SUPERSEDED.value
    assert closed["superseded_by"] == "f2"
    assert closed["valid_to"] == (NOW + timedelta(hours=1)).isoformat()
    assert closed["expired_at"] == (NOW + timedelta(days=1)).isoformat()
    assert graph.nodes[(FACTS, "f2")]["predecessor_ids"] == ["f1"]

    reread = await memory.get_facts(SCOPE, ["f1"])
    assert reread[0].status is FactStatus.SUPERSEDED
    assert reread[0].valid_to == NOW + timedelta(hours=1)


async def test_a_second_supersede_of_the_same_fact_is_refused() -> None:
    memory, graph = store()
    await memory.put_fact(fact("f1"))
    await memory.supersede(SCOPE, "f1", fact("f2"))

    with pytest.raises(ValueError, match="already"):
        await memory.supersede(SCOPE, "f1", fact("f3"))
    # The loser writes nothing: no third version, and the chain is unchanged.
    assert (FACTS, "f3") not in graph.nodes
    assert graph.nodes[(FACTS, "f1")]["superseded_by"] == "f2"


async def test_concurrent_supersedes_close_the_fact_exactly_once() -> None:
    memory, graph = store()
    await memory.put_fact(fact("f1"))
    started = asyncio.Event()
    release = asyncio.Event()
    reads = graph.get_nodes_by_field_in

    async def pause_on_the_first_read(
        collection: str,
        field_name: str,
        field_values: list[Any],
        return_fields: list[str] | None = None,
        transaction: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]:
        # The first supersede takes its snapshot, then stalls. The second one
        # closes the fact meanwhile, so the first resumes with a stale
        # "current" snapshot and can only lose at the compare-and-set.
        rows = await reads(
            collection,
            field_name,
            field_values,
            return_fields,
            transaction,
            raise_on_error=raise_on_error,
        )
        if collection == FACTS and not started.is_set():
            started.set()
            await release.wait()
        return rows

    graph.get_nodes_by_field_in = pause_on_the_first_read  # type: ignore[method-assign]
    first = asyncio.create_task(memory.supersede(SCOPE, "f1", fact("f2")))
    await started.wait()
    del graph.get_nodes_by_field_in
    second = asyncio.create_task(memory.supersede(SCOPE, "f1", fact("f3")))
    await second
    release.set()

    outcomes = await asyncio.gather(first, return_exceptions=True)
    assert isinstance(outcomes[0], ValueError)
    assert graph.nodes[(FACTS, "f1")]["status"] == FactStatus.SUPERSEDED.value
    assert graph.nodes[(FACTS, "f1")]["superseded_by"] == "f3"
    assert (FACTS, "f2") not in graph.nodes


async def test_history_returns_versions_oldest_first() -> None:
    memory, _graph = store()
    await memory.put_fact(fact("f1"))
    await memory.supersede(SCOPE, "f1", fact("f2"))
    await memory.supersede(SCOPE, "f2", fact("f3"))

    chain = await memory.history(SCOPE, "f3")
    assert [item.fact_id for item in chain] == ["f1", "f2"]
    assert await memory.history(SCOPE, "f1") == []
    # The current fact is not part of its own history, and an unknown one has none.
    assert await memory.history(SCOPE, "missing") == []
    assert await memory.history(OTHER_USER, "f3") == []


async def test_forget_removes_only_owned_records_and_reports_their_ids() -> None:
    memory, graph = store()
    await memory.put_turns(
        [turn("shared"), turn("mine", scope=AGENT_A), turn("theirs", scope=AGENT_B)]
    )
    await memory.put_turns([turn("foreign", scope=OTHER_USER)])
    await memory.put_fact(fact("fs"))
    await memory.put_fact(fact("fa", scope=AGENT_A))
    await memory.put_fact(fact("fb", scope=AGENT_B))

    turn_ids, fact_ids = await memory.forget(AGENT_A)

    assert turn_ids == ["mine"]
    assert fact_ids == ["fa"]
    assert (TURNS, "mine") not in graph.nodes
    assert (FACTS, "fa") not in graph.nodes
    # Shared memory and the other agent's private memory are readable but not owned.
    assert await memory.get_turns(AGENT_A, ["shared", "theirs"])
    assert await memory.get_facts(AGENT_A, ["fs", "fb"])

    everything = await memory.forget(SCOPE)
    # A user-level scope owns every agent's private memory of that user, and
    # nothing of another user.
    assert set(everything[0]) == {"shared", "theirs"}
    assert set(everything[1]) == {"fs", "fb"}
    assert set(graph.nodes) == {(TURNS, "foreign")}


async def test_delete_document_removes_only_owned_facts_of_that_document() -> None:
    memory, graph = store()
    await memory.put_fact(fact("a1", document_id="doc-a"))
    await memory.put_fact(fact("a2", document_id="doc-a"))
    await memory.put_fact(fact("b1", document_id="doc-b"))
    await memory.put_fact(fact("theirs", scope=OTHER_USER, document_id="doc-a"))

    removed = await memory.delete_document(SCOPE, "doc-a", keep={"a2"})

    assert removed == ["a1"]
    assert {key for _, key in graph.nodes} == {"a2", "b1", "theirs"}


async def test_the_new_fact_fields_survive_the_round_trip() -> None:
    memory, _ = store()
    await memory.put_fact(
        fact(
            "f1",
            document_id="doc-a",
            chunk_index=2,
            mentioned_at=NOW,
            caused_by=("f0",),
        )
    )
    [stored] = await memory.get_facts(SCOPE, ["f1"])
    assert stored.document_id == "doc-a"
    assert stored.chunk_index == 2
    assert stored.mentioned_at == NOW
    assert stored.caused_by == ("f0",)


async def test_cross_batch_entity_name_registry_keeps_first_canonical_spelling() -> (
    None
):
    memory, graph = store()

    await memory.remember_entity_names(
        SCOPE, {"Nate Smith": "Nate Smith", "Turtles": "Turtles"}
    )
    resolved = await memory.resolve_entity_names(SCOPE, ["nate smith", " turtles "])
    await memory.remember_entity_names(
        SCOPE, {"nate smith": "nate smith", "Riverside Park": "Riverside Park"}
    )

    assert resolved == {"nate smith": "Nate Smith", "turtles": "Turtles"}
    assert await memory.resolve_entity_names(OTHER_USER, ["Nate Smith"]) == {}
    entities = [
        node
        for (collection, _), node in graph.nodes.items()
        if collection == "weftmem_entities"
    ]
    assert len(entities) == 3
    assert sum(node["canonical_name"] == "Nate Smith" for node in entities) == 1


async def test_forget_removes_user_level_entity_registry() -> None:
    memory, graph = store()
    await memory.remember_entity_names(SCOPE, {"Nate": "Nate"})
    await memory.remember_entity_names(OTHER_USER, {"Nate": "Nate"})

    _ = await memory.forget(SCOPE)

    assert await memory.resolve_entity_names(SCOPE, ["Nate"]) == {}
    assert await memory.resolve_entity_names(OTHER_USER, ["Nate"]) == {"nate": "Nate"}
    entity_nodes = [
        node
        for (collection, _), node in graph.nodes.items()
        if collection == "weftmem_entities"
    ]
    assert len(entity_nodes) == 1
    assert entity_nodes[0]["user_id"] == OTHER_USER.user_id


async def test_owned_returns_what_forget_would_delete() -> None:
    memory, _ = store()
    await memory.put_turns([turn("t1"), turn("t2", scope=AGENT_A)])
    await memory.put_turns([turn("foreign", scope=OTHER_USER)])
    await memory.put_fact(fact("f1"))
    await memory.put_fact(fact("f2", scope=AGENT_A))

    turns, facts = await memory.owned(AGENT_A)
    assert [t.turn_id for t in turns] == ["t2"]
    assert [f.fact_id for f in facts] == ["f2"]


async def test_observation_fields_survive_the_round_trip() -> None:
    memory, _ = store()
    await memory.put_fact(
        fact(
            "o1",
            kind=FactKind.OBSERVATION,
            source_fact_ids=("f1", "f2"),
            consolidated_at=NOW,
        )
    )
    [stored] = await memory.get_facts(SCOPE, ["o1"])
    assert stored.kind is FactKind.OBSERVATION
    assert stored.source_fact_ids == ("f1", "f2")
    assert stored.consolidated_at == NOW
    assert stored.proof_count == 2


async def test_delete_facts_removes_only_owned_ids_and_reports_them() -> None:
    memory, graph = store()
    await memory.put_fact(fact("mine"))
    await memory.put_fact(fact("shared-by-agent", scope=AGENT_A))
    await memory.put_fact(fact("theirs", scope=OTHER_USER))

    deleted = await memory.delete_facts(
        AGENT_A, ["mine", "shared-by-agent", "theirs", "none"]
    )

    # An agent may delete its own, not the user's shared memory, nor a stranger's.
    assert deleted == ["shared-by-agent"]
    assert {key for _, key in graph.nodes} == {"mine", "theirs"}


async def test_unconsolidated_skips_read_facts_observations_and_closed_versions() -> (
    None
):
    memory, _ = store()
    await memory.put_fact(fact("late", valid_from=NOW + timedelta(days=2)))
    await memory.put_fact(fact("early", valid_from=NOW))
    await memory.put_fact(fact("read", consolidated_at=NOW))
    await memory.put_fact(
        fact("obs", kind=FactKind.OBSERVATION, source_fact_ids=("early",))
    )
    await memory.put_fact(fact("theirs", scope=OTHER_USER))
    await memory.put_fact(fact("retracted", status=FactStatus.RETRACTED))

    pending = await memory.unconsolidated(SCOPE, limit=10)

    assert [f.fact_id for f in pending] == ["early", "late"]
    assert [f.fact_id for f in await memory.unconsolidated(SCOPE, limit=1)] == ["early"]


async def test_facts_by_entities_reads_what_the_scope_may_see() -> None:
    memory, _ = store()
    await memory.put_fact(fact("mine", entities=("Nate", "turtles")))
    await memory.put_fact(fact("private", scope=AGENT_A, entities=("nate",)))
    await memory.put_fact(fact("theirs", scope=OTHER_USER, entities=("Nate",)))
    await memory.put_fact(fact("none", entities=("Joanna",)))

    found = await memory.facts_by_entities(AGENT_A, {"nate"}, per_entity_limit=5)
    assert {f.fact_id for f in found} == {"mine", "private"}

    only_user = await memory.facts_by_entities(SCOPE, {"nate"}, per_entity_limit=5)
    # A user-level reader does not see an agent's private memory.
    assert {f.fact_id for f in only_user} == {"mine"}


async def test_invisible_ids_are_skipped() -> None:
    memory, _graph = store()
    await memory.put_turns([turn("mine", scope=AGENT_A), turn("theirs", scope=AGENT_B)])
    await memory.put_fact(fact("fa", scope=AGENT_A))
    await memory.put_fact(fact("fb", scope=AGENT_B))

    assert await memory.get_turns(AGENT_B, ["mine", "theirs"]) == [
        turn("theirs", scope=AGENT_B)
    ]
    assert await memory.get_facts(AGENT_B, ["fa", "fb", "nope"]) == [
        fact("fb", scope=AGENT_B)
    ]
    # A fact this scope cannot see cannot be closed by it.
    with pytest.raises(KeyError):
        await memory.supersede(AGENT_B, "fa", fact("fx", scope=AGENT_B))
    with pytest.raises(KeyError):
        await memory.supersede(SCOPE, "missing", fact("fx"))
