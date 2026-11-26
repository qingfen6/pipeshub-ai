"""The dense channel must apply the scope rule in the store, not after it."""

from __future__ import annotations

from datetime import UTC, datetime, timedelta
from typing import TYPE_CHECKING

import pytest

from app.modules.weftmem.adapters.qdrant_index import (
    DimensionMismatch,
    QdrantIndexError,
    QdrantSearchIndex,
)
from app.modules.weftmem.models import ItemType, Scope
from app.modules.weftmem.ports import IndexedItem, OwnershipError
from tests.support.in_memory_vector_db import InMemoryVectorDBService

if TYPE_CHECKING:
    from app.services.vector_db.models import HybridSearchRequest, SearchResult

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
OTHER_ORG = Scope(org_id="org-2", user_id="user-1")
AGENT_A = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
AGENT_B = Scope(org_id="org-1", user_id="user-1", agent_id="agent-b")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


class FakeEmbedder:
    """A bag-of-words vector, so a query ranks texts sharing a word first.

    Summed code points rather than ``hash``: the mapping must hold across
    processes for the ordering assertions to mean anything.
    """

    def __init__(self, dimension: int = 8) -> None:
        self.dimension = dimension

    def _vector(self, text: str) -> list[float]:
        vector = [0.0] * self.dimension
        for word in text.casefold().split():
            vector[sum(map(ord, word)) % self.dimension] += 1.0
        return vector

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self._vector(text) for text in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return self._vector(text)


class FailingVectorDB(InMemoryVectorDBService):
    """A store that is down: the channel must raise, not answer "nothing"."""

    async def query_nearest_points(
        self, collection_name: str, requests: list[HybridSearchRequest]
    ) -> list[list[SearchResult]]:
        raise RuntimeError("store unavailable")


def item(
    item_id: str,
    text: str,
    scope: Scope = SCOPE,
    *,
    item_type: ItemType = ItemType.TURN,
    current: bool = True,
    occurred_at: datetime | None = NOW,
    valid_from: datetime | None = None,
    valid_to: datetime | None = None,
) -> IndexedItem:
    return IndexedItem(
        item_type=item_type,
        item_id=item_id,
        scope=scope,
        text=text,
        occurred_at=occurred_at,
        valid_from=valid_from,
        valid_to=valid_to,
        current=current,
    )


async def hit_ids(
    index: QdrantSearchIndex,
    scope: Scope,
    query: str,
    *,
    limit: int = 10,
    item_types: frozenset[ItemType] = frozenset(ItemType),
    as_of: datetime | None = None,
) -> list[str]:
    hits = await index.search(
        scope, query, limit=limit, item_types=item_types, as_of=as_of
    )
    return [hit.item_id for hit in hits]


async def test_search_never_crosses_users() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou", OTHER_USER)])
    assert await hit_ids(index, SCOPE, "hangzhou") == []


async def test_search_never_crosses_orgs() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou", OTHER_ORG)])
    assert await hit_ids(index, SCOPE, "hangzhou") == []


async def test_superseded_version_is_hidden_now_and_found_as_of() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert(
        [
            item(
                "f1",
                "user lives in hangzhou",
                item_type=ItemType.FACT,
                current=False,
                occurred_at=None,
                valid_from=NOW - timedelta(days=10),
                valid_to=NOW - timedelta(days=1),
            )
        ]
    )
    assert await hit_ids(index, SCOPE, "hangzhou") == []
    as_of = NOW - timedelta(days=5)
    assert await hit_ids(index, SCOPE, "hangzhou", as_of=as_of) == ["f1"]


async def test_dimension_mismatch_is_refused_without_dropping_the_collection() -> None:
    db = InMemoryVectorDBService()
    index = QdrantSearchIndex(db, FakeEmbedder(dimension=8))
    await index.upsert([item("t1", "user lives in hangzhou")])

    wider = QdrantSearchIndex(db, FakeEmbedder(dimension=4))
    with pytest.raises(DimensionMismatch):
        await wider.upsert([item("t2", "user lives in beijing")])
    with pytest.raises(DimensionMismatch):
        _ = await wider.search(
            SCOPE, "hangzhou", limit=10, item_types=frozenset(ItemType)
        )
    # The points the refused index would have overwritten are still there.
    assert await hit_ids(index, SCOPE, "hangzhou") == ["t1"]


async def test_embedder_dimension_change_is_refused_mid_process() -> None:
    embedder = FakeEmbedder(dimension=8)
    index = QdrantSearchIndex(InMemoryVectorDBService(), embedder)
    await index.upsert([item("t1", "user lives in hangzhou")])
    embedder.dimension = 4
    with pytest.raises(DimensionMismatch):
        await index.upsert([item("t2", "user lives in beijing")])


async def test_delete_removes_the_item_from_search() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert(
        [
            item("t1", "user lives in hangzhou"),
            item("t2", "user works in hangzhou"),
        ]
    )
    await index.delete(SCOPE, ["t1"])
    assert await hit_ids(index, SCOPE, "hangzhou") == ["t2"]


async def test_delete_of_an_unknown_id_is_a_no_op() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.delete(SCOPE, ["never-indexed"])


async def test_another_agents_memory_is_invisible() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou", AGENT_A)])
    assert await hit_ids(index, AGENT_B, "hangzhou") == []
    assert await hit_ids(index, AGENT_A, "hangzhou") == ["t1"]


async def test_shared_memory_is_visible_to_every_agent() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou")])
    assert await hit_ids(index, SCOPE, "hangzhou") == ["t1"]
    assert await hit_ids(index, AGENT_A, "hangzhou") == ["t1"]
    assert await hit_ids(index, AGENT_B, "hangzhou") == ["t1"]


async def test_agent_delete_cannot_erase_shared_memory() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou")])
    # The port asks every channel to leave other owners' ids alone, so this is
    # a silent no-op rather than an error (engine.forget only passes owned ids).
    await index.delete(AGENT_A, ["t1"])
    assert await hit_ids(index, SCOPE, "hangzhou") == ["t1"]


async def test_user_delete_removes_an_agents_private_memory() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou", AGENT_A)])
    await index.delete(SCOPE, ["t1"])
    assert await hit_ids(index, AGENT_A, "hangzhou") == []


async def test_upsert_refuses_to_move_an_id_across_scopes() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou")])
    with pytest.raises(OwnershipError):
        await index.upsert([item("t1", "someone else lives in beijing", OTHER_USER)])
    assert await hit_ids(index, SCOPE, "hangzhou") == ["t1"]


async def test_one_id_may_be_a_turn_and_a_fact() -> None:
    index = QdrantSearchIndex(InMemoryVectorDBService(), FakeEmbedder())
    await index.upsert(
        [
            item("x", "user lives in hangzhou"),
            item("x", "user lives in hangzhou", item_type=ItemType.FACT),
        ]
    )
    hits = await index.search(
        SCOPE, "hangzhou", limit=10, item_types=frozenset(ItemType)
    )
    assert {(hit.item_type, hit.item_id) for hit in hits} == {
        (ItemType.TURN, "x"),
        (ItemType.FACT, "x"),
    }
    facts = await index.search(
        SCOPE, "hangzhou", limit=10, item_types=frozenset({ItemType.FACT})
    )
    assert [(hit.item_type, hit.item_id) for hit in facts] == [(ItemType.FACT, "x")]


async def test_a_store_failure_is_raised_not_turned_into_no_hits() -> None:
    index = QdrantSearchIndex(FailingVectorDB(), FakeEmbedder())
    await index.upsert([item("t1", "user lives in hangzhou")])
    with pytest.raises(QdrantIndexError):
        _ = await index.search(
            SCOPE, "hangzhou", limit=10, item_types=frozenset(ItemType)
        )
