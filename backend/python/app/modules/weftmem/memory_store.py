"""In-memory MemoryStore: the reference implementation and the test double.

Production swaps in the Qdrant/Neo4j adapters; keeping a complete in-memory
one lets every ranking and versioning rule be tested without a database, and
gives the engine a working default.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING

from app.modules.weftmem.models import (
    Fact,
    FactStatus,
    IngestJob,
    entity_expansion,
    entity_key,
    is_unconsolidated,
    scope_owns,
    scope_visible,
)
from app.modules.weftmem.ports import OwnershipError

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from app.modules.weftmem.models import Scope, Turn

__all__ = ["InMemoryMemoryStore"]

_CURRENT = (FactStatus.ACTIVE, FactStatus.CONFLICTED)


class InMemoryMemoryStore:
    def __init__(self) -> None:
        super().__init__()
        self._turns: dict[str, Turn] = {}
        self._facts: dict[str, Fact] = {}
        self._ingest_jobs: dict[str, IngestJob] = {}
        self._entity_names: dict[tuple[str, str, str | None, str], str] = {}
        # Reverse of `superseded_by`, so history is a walk, not a scan.
        self._predecessor: dict[str, str] = {}
        self._lock = asyncio.Lock()

    async def put_turns(self, turns: Sequence[Turn]) -> None:
        async with self._lock:
            # Check the whole batch first so a conflict leaves nothing
            # half-written.
            for turn in turns:
                existing = self._turns.get(turn.turn_id)
                if existing is not None and existing.scope != turn.scope:
                    raise OwnershipError(turn.turn_id)
            for turn in turns:
                self._turns[turn.turn_id] = turn

    async def get_turns(self, scope: Scope, turn_ids: Sequence[str]) -> list[Turn]:
        found = (self._turns.get(turn_id) for turn_id in dict.fromkeys(turn_ids))
        return [t for t in found if t is not None and scope_visible(t.scope, scope)]

    async def put_fact(self, fact: Fact) -> None:
        async with self._lock:
            existing = self._facts.get(fact.fact_id)
            if existing is not None and existing.scope != fact.scope:
                raise OwnershipError(fact.fact_id)
            self._facts[fact.fact_id] = fact

    async def get_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[Fact]:
        found = (self._facts.get(fact_id) for fact_id in dict.fromkeys(fact_ids))
        return [f for f in found if f is not None and scope_visible(f.scope, scope)]

    async def supersede(self, scope: Scope, old_fact_id: str, new_fact: Fact) -> None:
        async with self._lock:
            old = self._facts.get(old_fact_id)
            if old is None or not scope_visible(old.scope, scope):
                raise KeyError(old_fact_id)
            if old.status not in _CURRENT:
                raise ValueError(f"fact {old_fact_id} is already {old.status.value}")
            if new_fact.scope != old.scope:
                raise ValueError("a new version must keep the scope of the old one")
            if new_fact.fact_id in self._facts:
                raise OwnershipError(new_fact.fact_id)
            # model_copy skips validation; rebuilding through model_validate
            # keeps the invariants (successor named, window ordered) enforced.
            closed = Fact.model_validate(
                {
                    **old.model_dump(),
                    "status": FactStatus.SUPERSEDED,
                    "superseded_by": new_fact.fact_id,
                    "valid_to": old.valid_to
                    or new_fact.valid_from
                    or new_fact.created_at,
                    "expired_at": new_fact.created_at,
                }
            )
            self._facts[old_fact_id] = closed
            self._facts[new_fact.fact_id] = new_fact
            self._predecessor[new_fact.fact_id] = old_fact_id

    async def history(self, scope: Scope, fact_id: str) -> list[Fact]:
        current = self._facts.get(fact_id)
        if current is None or not scope_visible(current.scope, scope):
            return []
        chain: list[Fact] = []
        cursor = self._predecessor.get(fact_id)
        while cursor is not None:
            previous = self._facts.get(cursor)
            if previous is None:
                break
            chain.append(previous)
            cursor = self._predecessor.get(cursor)
        chain.reverse()
        return chain

    async def delete_document(
        self, scope: Scope, document_id: str, *, keep: Collection[str] = ()
    ) -> list[str]:
        async with self._lock:
            doomed = [
                f.fact_id
                for f in self._facts.values()
                if f.document_id == document_id
                and f.fact_id not in keep
                and scope_owns(scope, f.scope)
            ]
            for fact_id in doomed:
                del self._facts[fact_id]
                _ = self._predecessor.pop(fact_id, None)
        return doomed

    async def delete_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[str]:
        async with self._lock:
            doomed = [
                fact_id
                for fact_id in dict.fromkeys(fact_ids)
                if (fact := self._facts.get(fact_id)) is not None
                and scope_owns(scope, fact.scope)
            ]
            for fact_id in doomed:
                del self._facts[fact_id]
                _ = self._predecessor.pop(fact_id, None)
        return doomed

    async def get_ingest_job(self, scope: Scope, job_id: str) -> IngestJob | None:
        job = self._ingest_jobs.get(job_id)
        return job if job is not None and scope_visible(job.scope, scope) else None

    async def put_ingest_job(self, job: IngestJob) -> None:
        async with self._lock:
            existing = self._ingest_jobs.get(job.job_id)
            if existing is not None and existing.scope != job.scope:
                raise OwnershipError(job.job_id)
            if existing is not None and existing.status == "completed":
                return
            self._ingest_jobs[job.job_id] = job

    async def pending_ingest_jobs(self, scope: Scope, *, limit: int) -> list[IngestJob]:
        jobs = [
            job
            for job in self._ingest_jobs.values()
            if scope_owns(scope, job.scope)
            and job.status in {"queued", "running", "failed"}
            and job.attempts < 3
        ]
        jobs.sort(key=lambda job: (job.created_at, job.job_id))
        return jobs[: max(limit, 0)]

    async def update_ingest_job(self, job: IngestJob) -> None:
        async with self._lock:
            existing = self._ingest_jobs.get(job.job_id)
            if existing is None or not scope_owns(job.scope, existing.scope):
                raise KeyError(job.job_id)
            self._ingest_jobs[job.job_id] = job

    async def resolve_entity_names(
        self, scope: Scope, names: Sequence[str]
    ) -> dict[str, str]:
        owner = (scope.org_id, scope.user_id, scope.agent_id)
        keys = {entity_key(name) for name in names if entity_key(name)}
        return {
            key: canonical
            for (
                org_id,
                user_id,
                agent_id,
                key,
            ), canonical in self._entity_names.items()
            if (org_id, user_id, agent_id) == owner and key in keys
        }

    async def remember_entity_names(
        self, scope: Scope, aliases: Mapping[str, str]
    ) -> None:
        owner = (scope.org_id, scope.user_id, scope.agent_id)
        async with self._lock:
            for alias, canonical in aliases.items():
                key = entity_key(alias)
                if key:
                    _ = self._entity_names.setdefault(
                        (*owner, key), " ".join(canonical.split())
                    )

    async def facts_by_entities(
        self, scope: Scope, entity_keys: Collection[str], *, per_entity_limit: int
    ) -> list[Fact]:
        return entity_expansion(
            (f for f in self._facts.values() if scope_visible(f.scope, scope)),
            entity_keys,
            per_entity_limit,
        )

    async def unconsolidated(self, scope: Scope, *, limit: int) -> list[Fact]:
        pending = [
            f
            for f in self._facts.values()
            if scope_owns(scope, f.scope) and is_unconsolidated(f)
        ]
        pending.sort(key=lambda f: (f.valid_from or f.created_at, f.fact_id))
        return pending[: max(limit, 0)]

    async def owned(self, scope: Scope) -> tuple[list[Turn], list[Fact]]:
        turns = [t for t in self._turns.values() if scope_owns(scope, t.scope)]
        facts = [f for f in self._facts.values() if scope_owns(scope, f.scope)]
        return turns, facts

    async def forget(self, scope: Scope) -> tuple[list[str], list[str]]:
        async with self._lock:
            turn_ids = [
                t.turn_id for t in self._turns.values() if scope_owns(scope, t.scope)
            ]
            fact_ids = [
                f.fact_id for f in self._facts.values() if scope_owns(scope, f.scope)
            ]
            for turn_id in turn_ids:
                del self._turns[turn_id]
            for fact_id in fact_ids:
                del self._facts[fact_id]
                _ = self._predecessor.pop(fact_id, None)
            for job_id in [
                job_id
                for job_id, job in self._ingest_jobs.items()
                if scope_owns(scope, job.scope)
            ]:
                self._ingest_jobs.pop(job_id, None)
            if scope.agent_id is None:
                self._entity_names = {
                    key: value
                    for key, value in self._entity_names.items()
                    if key[:2] != (scope.org_id, scope.user_id)
                }
            else:
                self._entity_names = {
                    key: value
                    for key, value in self._entity_names.items()
                    if key[:3] != (scope.org_id, scope.user_id, scope.agent_id)
                }
        return turn_ids, fact_ids
