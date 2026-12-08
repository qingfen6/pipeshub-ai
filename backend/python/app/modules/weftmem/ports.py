"""Storage ports WeftMem's engine is written against.

The engine never talks to a database directly: production adapters wrap
PipesHub's `IGraphDBProvider` / `IVectorDBService`, tests use the in-memory
implementations. Every method takes the reader's or writer's `Scope`, and an
implementation must apply `scope_visible` inside its query, so a missing
filter cannot leak another user's memory through a post-filter bug.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import datetime  # noqa: TC003 - dataclass field type
from typing import TYPE_CHECKING, Protocol

if TYPE_CHECKING:
    from collections.abc import Collection, Mapping, Sequence

    from app.modules.weftmem.models import (
        Fact,
        IngestJob,
        ItemType,
        RecallHit,
        RetainItem,
        Scope,
        Turn,
    )

__all__ = [
    "Extractor",
    "IndexHit",
    "IndexedItem",
    "MemoryStore",
    "OwnershipError",
    "Reranker",
    "SearchIndex",
]


class OwnershipError(ValueError):
    """An id already belongs to a different scope. Ids are global, so
    accepting the write would silently move one user's record to another."""


class MemoryStore(Protocol):
    """System of record for turns and fact versions."""

    async def put_turns(self, turns: Sequence[Turn]) -> None:
        """Idempotent on `turn_id`: re-sending a turn must not duplicate it.
        Raises `OwnershipError` if the id is already stored under another
        scope."""
        ...

    async def get_turns(self, scope: Scope, turn_ids: Sequence[str]) -> list[Turn]:
        """Visible turns among `turn_ids`, in request order; unknown or
        invisible ids are skipped."""
        ...

    async def put_fact(self, fact: Fact) -> None:
        """Raises `OwnershipError` like `put_turns`."""
        ...

    async def get_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[Fact]: ...

    async def supersede(self, scope: Scope, old_fact_id: str, new_fact: Fact) -> None:
        """Atomically store `new_fact` and close `old_fact_id` (status
        SUPERSEDED, `superseded_by`, `valid_to`/`expired_at` set).

        Raises `KeyError` if the old fact is not visible in `scope`, so a
        stale conflict decision cannot close someone else's fact; and
        `ValueError` if the old fact is no longer current or `new_fact` has a
        different scope, so one version is never closed twice and a chain
        never spans owners."""
        ...

    async def history(self, scope: Scope, fact_id: str) -> list[Fact]:
        """Every earlier version that `fact_id` replaced, oldest first."""
        ...

    async def delete_document(
        self, scope: Scope, document_id: str, *, keep: Collection[str] = ()
    ) -> list[str]:
        """Delete the facts `scope` owns (`scope_owns`) that were read from
        `document_id`, except those named in `keep`, and return their ids so
        the caller can cascade to every index. Turns are the verbatim source
        and belong to no document, so they stay.

        This is Hindsight's `delete_document` (`memory_engine.py`), which is
        what its default `update_mode="replace"` runs before writing the new
        extraction. `keep` lets the caller write first and delete after, so a
        failed write never leaves a document with nothing."""
        ...

    async def delete_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[str]:
        """Delete the named facts `scope` owns (`scope_owns`) and return the ids
        actually deleted, so the caller can cascade to every index; ids that do
        not exist or belong to someone else are skipped. Hindsight's
        `delete_observation`: a retired belief is removed, not versioned."""
        ...

    async def get_ingest_job(self, scope: Scope, job_id: str) -> IngestJob | None:
        """Read a job only when it belongs to the requested scope."""
        ...

    async def put_ingest_job(self, job: IngestJob) -> None:
        """Persist/update a stable extraction job; writes are idempotent by job_id."""
        ...

    async def pending_ingest_jobs(self, scope: Scope, *, limit: int) -> list[IngestJob]:
        """Queued/running jobs owned by the scope, oldest first."""
        ...

    async def update_ingest_job(self, job: IngestJob) -> None:
        """Persist the job's latest state and retry count."""
        ...

    async def resolve_entity_names(
        self, scope: Scope, names: Sequence[str]
    ) -> dict[str, str]:
        """Cross-batch canonical names for a scoped entity registry. Keys and returned
        names are normalized/canonical spellings; absent keys are not returned."""
        ...

    async def remember_entity_names(
        self, scope: Scope, aliases: Mapping[str, str]
    ) -> None:
        """Remember alias-key -> canonical-name mappings without overwriting an
        alias another batch already established for the same user."""
        ...

    async def facts_by_entities(
        self, scope: Scope, entity_keys: Collection[str], *, per_entity_limit: int
    ) -> list[Fact]:
        """Current facts visible to `scope` that mention any of `entity_keys`
        (`models.entity_key` of a name), newest first, at most
        `per_entity_limit` per entity: upstream's `link_expansion_per_entity_limit`,
        which keeps an entity everyone mentions from exploding the expansion.
        Each fact once, however many of the keys it names."""
        ...

    async def unconsolidated(self, scope: Scope, *, limit: int) -> list[Fact]:
        """Up to `limit` facts `scope` owns that consolidation has not read yet:
        active, not an observation, `consolidated_at` unset. Oldest event time
        first, so a later fact reads as the change it is."""
        ...

    async def owned(self, scope: Scope) -> tuple[list[Turn], list[Fact]]:
        """Every turn and fact `scope` owns (`scope_owns`), for rebuilding an
        index from the system of record. Order is not specified."""
        ...

    async def forget(self, scope: Scope) -> tuple[list[str], list[str]]:
        """Delete every turn and fact `scope` owns (see `scope_owns`) and
        return their ids (turn_ids, fact_ids), so the caller can cascade the
        deletion to every index."""
        ...


@dataclass(frozen=True, slots=True)
class IndexedItem:
    item_type: ItemType
    item_id: str
    scope: Scope
    text: str
    occurred_at: datetime | None = None
    # Event-time window for facts; turns leave both None.
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    # Only current versions are indexed as searchable by default; a
    # superseded version stays indexed with `current=False` for as-of recall.
    current: bool = True


@dataclass(frozen=True, slots=True)
class IndexHit:
    item_type: ItemType
    item_id: str
    # Channel-native score, higher is better. Only the order is used by
    # fusion; values from different channels are never compared.
    score: float


class SearchIndex(Protocol):
    """One retrieval channel (lexical, dense, ...)."""

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        """Keyed by (item_type, item_id). Raises `OwnershipError` if the key
        is already indexed under another scope."""
        ...

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        """Remove items with these ids that `scope` owns (`scope_owns`), of
        any item type; others are left alone."""
        ...

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        """Best first. `as_of=None` searches current items only; a moment
        searches items whose event-time window contains it."""
        ...


class Extractor(Protocol):
    """Reads content items and returns the facts they state.

    The input is the content item, not a conversation: Hindsight's retain takes
    `RetainContent`s and chunks each one itself, so a caller never decides where
    a fact boundary falls. A failed extraction raises; returning no facts would
    look like content that said nothing memorable.
    """

    async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
        """Facts for `items`, all owned by `scope`."""
        ...


class Reranker(Protocol):
    """Reads a question and a passage together and reorders what fusion found.

    Separate from `SearchIndex` on purpose: a channel ranks passages without
    seeing the pairs, a reranker sees them, and mixing the two would hide which
    one produced the order.
    """

    async def rerank(
        self, query: str, hits: Sequence[RecallHit], *, top_n: int
    ) -> list[RecallHit]:
        """Best `top_n` of `hits` for `query`; scores stay as fusion left them."""
        ...
