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
    from collections.abc import Sequence

    from app.modules.weftmem.models import Fact, ItemType, RecallHit, Scope, Turn

__all__ = [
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
