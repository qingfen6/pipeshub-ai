"""System of record for WeftMem turns and fact versions over the host graph.

The version chain lives in node fields, not edges: a new edge collection would
need its own relationship registration, and nothing here is ever traversed.
Closing a version is a compare-and-set on ``status``, so two writers cannot
both retire the same fact.
"""

from __future__ import annotations

import hashlib
from typing import TYPE_CHECKING, Any, Protocol

from app.modules.weftmem.models import (
    Fact,
    FactStatus,
    IngestJob,
    Scope,
    Turn,
    entity_expansion,
    entity_key,
    is_unconsolidated,
    scope_owns,
    scope_visible,
)
from app.modules.weftmem.ports import OwnershipError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from app.services.graph_db.interface.graph_db_provider import IGraphDBProvider

__all__ = ["GraphStoreError", "Neo4jMemoryStore"]

TURNS = "weftmem_turns"
FACTS = "weftmem_facts"
ENTITIES = "weftmem_entities"
INGEST_JOBS = "weftmem_ingest_jobs"

_CURRENT = frozenset({FactStatus.ACTIVE.value, FactStatus.CONFLICTED.value})


class GraphStoreError(RuntimeError):
    """A graph call failed or reported failure. Never swallowed into an empty
    result: a store that quietly answers "nothing" reads as forgotten memory."""


class _Graph(Protocol):
    """The slice of ``IGraphDBProvider`` this store uses.

    Naming the methods keeps the file checkable without importing the
    provider, whose module pulls the whole backend into type-checking.
    """

    async def batch_upsert_nodes(
        self,
        nodes: list[dict[str, Any]],
        collection: str,
        transaction: str | None = None,
    ) -> bool | None: ...

    async def delete_nodes(
        self, keys: list[str], collection: str, transaction: str | None = None
    ) -> bool: ...

    async def get_nodes_by_field_in(
        self,
        collection: str,
        field_name: str,
        field_values: list[Any],
        return_fields: list[str] | None = None,
        transaction: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]: ...

    async def ensure_nodes(
        self,
        nodes: list[dict[str, Any]],
        collection: str,
        transaction: str | None = None,
    ) -> None: ...

    async def get_nodes_by_filters(
        self,
        collection: str,
        filters: dict[str, Any],
        return_fields: list[str] | None = None,
        transaction: str | None = None,
        *,
        raise_on_error: bool = False,
    ) -> list[dict[str, Any]]: ...

    async def update_node_fields_if_match(
        self,
        key: str,
        collection: str,
        updates: dict[str, Any],
        expected: dict[str, Any],
        transaction: str | None = None,
    ) -> bool: ...


class Neo4jMemoryStore:
    def __init__(self, graph: IGraphDBProvider) -> None:
        super().__init__()
        # The constructor must not touch the network: the engine builds the
        # store before it knows whether this request will use it.
        self._graph: _Graph = graph

    async def put_turns(self, turns: Sequence[Turn]) -> None:
        # The whole batch is checked before anything is written, so a conflict
        # leaves the store exactly as it was.
        existing = await self._by_ids(TURNS, [turn.turn_id for turn in turns])
        for turn in turns:
            stored = existing.get(turn.turn_id)
            if stored is not None and _scope_of(stored) != turn.scope:
                raise OwnershipError(turn.turn_id)
        await self._upsert(TURNS, [_turn_node(turn) for turn in turns])

    async def get_turns(self, scope: Scope, turn_ids: Sequence[str]) -> list[Turn]:
        found = await self._by_ids(TURNS, list(dict.fromkeys(turn_ids)))
        return [
            _turn_from_node(found[turn_id])
            for turn_id in dict.fromkeys(turn_ids)
            if turn_id in found and scope_visible(_scope_of(found[turn_id]), scope)
        ]

    async def put_fact(self, fact: Fact) -> None:
        existing = await self._by_ids(FACTS, [fact.fact_id])
        stored = existing.get(fact.fact_id)
        if stored is not None and _scope_of(stored) != fact.scope:
            raise OwnershipError(fact.fact_id)
        await self._upsert(FACTS, [_fact_node(fact)])

    async def get_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[Fact]:
        found = await self._by_ids(FACTS, list(dict.fromkeys(fact_ids)))
        return [
            _fact_from_node(found[fact_id])
            for fact_id in dict.fromkeys(fact_ids)
            if fact_id in found and scope_visible(_scope_of(found[fact_id]), scope)
        ]

    async def supersede(self, scope: Scope, old_fact_id: str, new_fact: Fact) -> None:
        found = await self._by_ids(FACTS, [old_fact_id, new_fact.fact_id])
        old_node = found.get(old_fact_id)
        # Not visible here, including unknown: a stale conflict decision must
        # not be able to close a fact this scope cannot see.
        if old_node is None or not scope_visible(_scope_of(old_node), scope):
            raise KeyError(old_fact_id)
        old = _fact_from_node(old_node)
        if old.status.value not in _CURRENT:
            raise ValueError(f"fact {old_fact_id} is already {old.status.value}")
        if new_fact.scope != old.scope:
            raise ValueError("a new version must keep the scope of the old one")
        if new_fact.fact_id in found:
            raise OwnershipError(new_fact.fact_id)
        closed = Fact.model_validate(
            {
                **old.model_dump(),
                "status": FactStatus.SUPERSEDED,
                "superseded_by": new_fact.fact_id,
                "valid_to": old.valid_to or new_fact.valid_from or new_fact.created_at,
                "expired_at": new_fact.created_at,
            }
        )
        # Closing is the atomic step: the expectation is the status read
        # above, so a close that landed in between makes this CAS fail —
        # that is the loser path, and the new version is then never written.
        applied = await self._graph.update_node_fields_if_match(
            old_fact_id,
            FACTS,
            _close_fields(closed),
            {"status": old_node["status"]},
        )
        if not applied:
            raise ValueError(f"fact {old_fact_id} is already closed")
        try:
            await self._upsert(
                FACTS,
                [
                    _fact_node(
                        new_fact,
                        predecessor_ids=[
                            old_fact_id,
                            *old_node.get("predecessor_ids", []),
                        ],
                    )
                ],
            )
        except GraphStoreError:
            # The old version is already closed. Put it back so a failed
            # insert does not leave a chain with no current version; its own
            # predecessors must survive the rewrite.
            await self._upsert(
                FACTS,
                [
                    _fact_node(
                        old, predecessor_ids=list(old_node.get("predecessor_ids", []))
                    )
                ],
            )
            raise

    async def history(self, scope: Scope, fact_id: str) -> list[Fact]:
        found = await self._by_ids(FACTS, [fact_id])
        node = found.get(fact_id)
        if node is None or not scope_visible(_scope_of(node), scope):
            return []
        # Stored newest-first, returned oldest-first, matching the in-memory store.
        predecessors = list(node.get("predecessor_ids", []))
        earlier = await self._by_ids(FACTS, predecessors)
        return [
            _fact_from_node(earlier[pid])
            for pid in reversed(predecessors)
            if pid in earlier
        ]

    async def delete_document(
        self, scope: Scope, document_id: str, *, keep: Collection[str] = ()
    ) -> list[str]:
        rows = await self._owned_rows(FACTS, scope, {"document_id": document_id})
        doomed = [row["fact_id"] for row in rows if row["fact_id"] not in keep]
        await self._delete(FACTS, doomed)
        return doomed

    async def delete_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[str]:
        wanted = list(dict.fromkeys(fact_ids))
        found = await self._by_ids(FACTS, wanted)
        doomed = [
            fact_id
            for fact_id in wanted
            if fact_id in found and scope_owns(scope, _scope_of(found[fact_id]))
        ]
        await self._delete(FACTS, doomed)
        return doomed

    async def get_ingest_job(self, scope: Scope, job_id: str) -> IngestJob | None:
        found = await self._by_ids(INGEST_JOBS, [job_id])
        node = found.get(job_id)
        if node is None or not scope_visible(_scope_of(node), scope):
            return None
        return _job_from_node(node)

    async def put_ingest_job(self, job: IngestJob) -> None:
        existing = await self.get_ingest_job(job.scope, job.job_id)
        if existing is not None and existing.status == "completed":
            return
        # Scope is stored flat: the provider cannot keep a nested map as a
        # property and would turn it into a JSON string.
        node = {
            **job.model_dump(mode="json", exclude={"scope"}),
            "id": job.job_id,
            "org_id": job.scope.org_id,
            "user_id": job.scope.user_id,
            "agent_id": job.scope.agent_id,
            "turn_ids": list(job.turn_ids),
        }
        await self._upsert(INGEST_JOBS, [node])

    async def pending_ingest_jobs(self, scope: Scope, *, limit: int) -> list[IngestJob]:
        rows = await self._owned_rows(INGEST_JOBS, scope)
        rows = [
            row
            for row in rows
            if row.get("status") in {"queued", "running", "failed"}
            and int(row.get("attempts", 0)) < 3
        ]
        rows.sort(
            key=lambda row: (str(row.get("created_at", "")), str(row.get("id", "")))
        )
        return [_job_from_node(row) for row in rows[: max(limit, 0)]]

    async def update_ingest_job(self, job: IngestJob) -> None:
        await self.put_ingest_job(job)

    async def resolve_entity_names(
        self, scope: Scope, names: Sequence[str]
    ) -> dict[str, str]:
        keys = sorted({entity_key(name) for name in names if entity_key(name)})
        if not keys:
            return {}
        try:
            rows = await self._graph.get_nodes_by_field_in(
                ENTITIES,
                "entity_key",
                keys,
                transaction=None,
                raise_on_error=True,
            )
        except Exception as exc:
            raise GraphStoreError("reading weftmem entities failed") from exc
        return {
            str(row["entity_key"]): str(row["canonical_name"])
            for row in rows
            if row.get("org_id") == scope.org_id
            and row.get("user_id") == scope.user_id
            and row.get("entity_key") is not None
            and row.get("canonical_name") is not None
        }

    async def remember_entity_names(
        self, scope: Scope, aliases: Mapping[str, str]
    ) -> None:
        # Canonical entity names are shared at user scope, just like facts with
        # agent_id=None; an agent-private fact may resolve to the same person.
        owner = f"{scope.org_id}/{scope.user_id}"
        nodes: list[dict[str, Any]] = []
        for alias, canonical in aliases.items():
            key = entity_key(alias)
            if not key:
                continue
            digest = hashlib.sha256(f"{owner}/{key}".encode()).hexdigest()
            nodes.append(
                {
                    "id": f"weftmem-entity-{digest}",
                    "org_id": scope.org_id,
                    "user_id": scope.user_id,
                    "agent_id": None,
                    "entity_key": key,
                    "canonical_name": " ".join(canonical.split()),
                }
            )
        if not nodes:
            return
        try:
            await self._graph.ensure_nodes(nodes, ENTITIES)
        except Exception as exc:
            raise GraphStoreError("writing weftmem entities failed") from exc

    async def facts_by_entities(
        self, scope: Scope, entity_keys: Collection[str], *, per_entity_limit: int
    ) -> list[Fact]:
        # Read rules, not delete rules: what the reader may see, in its own
        # scope and the user's shared memory.
        try:
            rows = await self._graph.get_nodes_by_filters(
                FACTS,
                {"org_id": scope.org_id, "user_id": scope.user_id},
                raise_on_error=True,
            )
        except Exception as exc:
            raise GraphStoreError(f"listing {FACTS} failed") from exc
        visible = (
            _fact_from_node(row) for row in rows if scope_visible(_scope_of(row), scope)
        )
        return entity_expansion(visible, entity_keys, per_entity_limit)

    async def unconsolidated(self, scope: Scope, *, limit: int) -> list[Fact]:
        rows = await self._owned_rows(FACTS, scope)
        pending = [f for f in map(_fact_from_node, rows) if is_unconsolidated(f)]
        pending.sort(key=lambda f: (f.valid_from or f.created_at, f.fact_id))
        return pending[: max(limit, 0)]

    async def owned(self, scope: Scope) -> tuple[list[Turn], list[Fact]]:
        turns = await self._owned_rows(TURNS, scope)
        facts = await self._owned_rows(FACTS, scope)
        return (
            [_turn_from_node(row) for row in turns],
            [_fact_from_node(row) for row in facts],
        )

    async def forget(self, scope: Scope) -> tuple[list[str], list[str]]:
        turn_ids = await self._owned_ids(TURNS, scope, "turn_id")
        fact_ids = await self._owned_ids(FACTS, scope, "fact_id")
        await self._delete(TURNS, turn_ids)
        await self._delete(FACTS, fact_ids)
        entity_rows = await self._owned_rows(ENTITIES, scope)
        await self._delete(ENTITIES, [str(row["id"]) for row in entity_rows])
        job_rows = await self._owned_rows(INGEST_JOBS, scope)
        await self._delete(INGEST_JOBS, [str(row["id"]) for row in job_rows])
        return turn_ids, fact_ids

    async def _by_ids(
        self, collection: str, ids: list[str]
    ) -> dict[str, dict[str, Any]]:
        if not ids:
            return {}
        try:
            rows = await self._graph.get_nodes_by_field_in(
                collection, "id", ids, raise_on_error=True
            )
        except Exception as exc:
            raise GraphStoreError(f"reading {collection} failed") from exc
        return {row["id"]: row for row in rows}

    async def _owned_ids(
        self, collection: str, scope: Scope, id_field: str
    ) -> list[str]:
        rows = await self._owned_rows(collection, scope)
        return [row[id_field] for row in rows]

    async def _owned_rows(
        self,
        collection: str,
        scope: Scope,
        extra: dict[str, Any] | None = None,
    ) -> list[dict[str, Any]]:
        # agent_id=None owns every agent of the user, so it cannot be an
        # equality filter; the agent case can, and must, be filtered in the store.
        filters: dict[str, Any] = {"org_id": scope.org_id, "user_id": scope.user_id}
        if scope.agent_id is not None:
            filters["agent_id"] = scope.agent_id
        filters.update(extra or {})
        try:
            rows = await self._graph.get_nodes_by_filters(
                collection, filters, raise_on_error=True
            )
        except Exception as exc:
            raise GraphStoreError(f"listing {collection} failed") from exc
        return [row for row in rows if scope_owns(scope, _scope_of(row))]

    async def _upsert(self, collection: str, nodes: list[dict[str, Any]]) -> None:
        if not nodes:
            return
        try:
            written = await self._graph.batch_upsert_nodes(nodes, collection)
        except Exception as exc:
            raise GraphStoreError(f"writing {collection} failed") from exc
        if not written:
            raise GraphStoreError(f"writing {collection} reported failure")

    async def _delete(self, collection: str, keys: list[str]) -> None:
        if not keys:
            return
        try:
            removed = await self._graph.delete_nodes(keys, collection)
        except Exception as exc:
            raise GraphStoreError(f"deleting {collection} failed") from exc
        if not removed:
            raise GraphStoreError(f"deleting {collection} reported failure")


def _scope_of(node: dict[str, Any]) -> Scope:
    return Scope.model_validate(
        {
            "org_id": node["org_id"],
            "user_id": node["user_id"],
            "agent_id": node.get("agent_id"),
        }
    )


def _turn_from_node(node: dict[str, Any]) -> Turn:
    # Scope is stored flat, so it is rebuilt here; validation stays in models.py.
    return Turn.model_validate({**node, "scope": _scope_of(node)})


def _fact_from_node(node: dict[str, Any]) -> Fact:
    return Fact.model_validate({**node, "scope": _scope_of(node)})


def _job_from_node(node: dict[str, Any]) -> IngestJob:
    # A node written by an earlier build still carries a stringified `scope`;
    # the flat fields are authoritative either way.
    return IngestJob.model_validate({**node, "scope": _scope_of(node)})


def _scope_fields(scope: Scope) -> dict[str, Any]:
    # Stored flat: the provider's equality filters cannot see inside a nested object.
    return {
        "org_id": scope.org_id,
        "user_id": scope.user_id,
        "agent_id": scope.agent_id,
    }


def _stamp(moment: object) -> str | None:
    if moment is None:
        return None
    return moment.isoformat()  # type: ignore[attr-defined]


def _turn_node(turn: Turn) -> dict[str, Any]:
    return {
        "id": turn.turn_id,
        **_scope_fields(turn.scope),
        "turn_id": turn.turn_id,
        "conversation_id": turn.conversation_id,
        "role": turn.role.value,
        "speaker": turn.speaker,
        "text": turn.text,
        "occurred_at": _stamp(turn.occurred_at),
        "source_ref": turn.source_ref,
    }


def _fact_node(fact: Fact, predecessor_ids: list[str] | None = None) -> dict[str, Any]:
    return {
        "id": fact.fact_id,
        **_scope_fields(fact.scope),
        "fact_id": fact.fact_id,
        "kind": fact.kind.value,
        "text": fact.text,
        "speaker": fact.speaker,
        "subject": fact.subject,
        "predicate": fact.predicate,
        "object": fact.object,
        "entities": list(fact.entities),
        "valid_from": _stamp(fact.valid_from),
        "valid_to": _stamp(fact.valid_to),
        "created_at": _stamp(fact.created_at),
        "expired_at": _stamp(fact.expired_at),
        "status": fact.status.value,
        "superseded_by": fact.superseded_by,
        "confidence": fact.confidence,
        "importance": fact.importance,
        "episode_id": fact.episode_id,
        "source_turn_ids": list(fact.source_turn_ids),
        "suspicious": fact.suspicious,
        "document_id": fact.document_id,
        "chunk_index": fact.chunk_index,
        "mentioned_at": _stamp(fact.mentioned_at),
        "caused_by": list(fact.caused_by),
        "source_fact_ids": list(fact.source_fact_ids),
        "consolidated_at": _stamp(fact.consolidated_at),
        "predecessor_ids": [] if predecessor_ids is None else predecessor_ids,
    }


def _close_fields(closed: Fact) -> dict[str, Any]:
    """Only what closing changes. Merging the whole node would also blank
    ``predecessor_ids``, which the old version still needs for its own history."""
    return {
        "status": closed.status.value,
        "superseded_by": closed.superseded_by,
        "valid_to": _stamp(closed.valid_to),
        "expired_at": _stamp(closed.expired_at),
    }
