"""Dense retrieval channel for WeftMem over the host's vector store.

The isolation rule (``scope_visible``) is applied by the store, not after it:
a channel that pages a whole collection back and filters in Python has already
read another owner's text, and one post-filter bug turns that into a leak.
Only the event-time window of an ``as_of`` read is narrowed here, because the
provider-neutral filter carries value membership, not ranges.
"""

from __future__ import annotations

import asyncio
import uuid
from datetime import datetime
from typing import TYPE_CHECKING, Protocol, cast

from app.modules.weftmem.models import ItemType, Scope, scope_owns
from app.modules.weftmem.ports import IndexedItem, IndexHit, OwnershipError
from app.services.vector_db.models import (
    CollectionConfig,
    HybridSearchRequest,
    VectorPoint,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Iterable, Mapping, Sequence

    from app.services.vector_db.interface.vector_db import IVectorDBService
    from app.services.vector_db.models import FilterValue

__all__ = [
    "CachingEmbedder",
    "DimensionMismatch",
    "Embedder",
    "QdrantIndexError",
    "QdrantSearchIndex",
]

# Some stores only accept UUID point ids, and one id may name both a turn and a
# fact, so the point id is derived from the pair.
_NAMESPACE = uuid.UUID("6ba7b810-9dad-11d1-80b4-00c04fd430c8")

#: Marks a record every agent of the user shares. Agent ids are UUIDs, so a
#: literal "*" cannot be mistaken for one.
_SHARED_AGENT = "*"
_STATUS_CURRENT = "current"
_STATUS_SUPERSEDED = "superseded"

# The host reserves this payload path for the organisation, and every delete
# and payload update must pin it.
_ORG_FIELD = "metadata.orgId"


class CachingEmbedder:
    """Embeds each question once, however many channels ask.

    A recall asks the dense channel, the temporal arm and the graph arm, and the
    last two rank from the dense channel too, so one question reaches the
    embedder three times at once. Upstream shares one semantic candidate pool
    between its arms for the same reason (`preselected_semantic_seeds`). Here
    the sharing is at the cheapest place: the embedding, which on a busy CPU is
    most of a recall.

    Callers share one in-flight call, and the call is shielded: a recall that is
    cut off by its timeout leaves the embedding to finish, so the next attempt
    finds it done. A failed call is forgotten, not cached.
    """

    def __init__(self, inner: Embedder, *, max_entries: int = 64) -> None:
        super().__init__()
        self._inner = inner
        self._max_entries = max_entries
        self._queries: dict[str, asyncio.Future[list[float]]] = {}

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return await self._inner.aembed_documents(texts)

    async def aembed_query(self, text: str) -> list[float]:
        shared = self._queries.get(text)
        if shared is None:
            shared = asyncio.ensure_future(self._inner.aembed_query(text))
            self._queries[text] = shared
            shared.add_done_callback(lambda done: self._settle(text, done))
            while len(self._queries) > self._max_entries:
                del self._queries[next(iter(self._queries))]
        return await asyncio.shield(shared)

    def _settle(self, text: str, done: asyncio.Future[list[float]]) -> None:
        # Never cache a failure; reading the exception also keeps it from being
        # logged as unretrieved when every caller has already given up.
        failed = done.cancelled() or done.exception() is not None
        if failed and self._queries.get(text) is done:
            del self._queries[text]


class QdrantIndexError(RuntimeError):
    """A store or embedder call failed. Never swallowed into an empty result:
    a channel that quietly answers "nothing" is a recall bug nobody notices,
    while the engine already isolates a failing channel by itself."""


class DimensionMismatch(QdrantIndexError):
    """The collection's vectors and the embedder's disagree. Never repaired by
    dropping the collection: that would destroy every remembered item."""


class Embedder(Protocol):
    """The embedding provider this channel needs.

    Deliberately async and minimal: every embedder in the host already offers
    these two, and awaiting them keeps the event loop free while a slow local
    model runs.
    """

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def aembed_query(self, text: str) -> list[float]: ...


class QdrantSearchIndex:
    """WeftMem's dense search channel on top of ``IVectorDBService``.

    Constructing this opens no connection and reads no configuration: the
    collection is created on first use, from the embedder's dimension, so a
    process that never recalls WeftMem never touches the store.
    """

    def __init__(
        self,
        vector_db: IVectorDBService,
        embedder: Embedder,
        collection: str = "weftmem_memory",
    ) -> None:
        super().__init__()
        self._vector_db = vector_db
        self._embedder = embedder
        self._collection = collection
        self._dimension: int | None = None
        self._ready = False
        self._lock: asyncio.Lock | None = None

    # ------------------------------------------------------------------
    # Write
    # ------------------------------------------------------------------

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        if not items:
            return
        vectors = await _wrapped(
            "embed the items",
            lambda: self._embedder.aembed_documents([item.text for item in items]),
        )
        if len(vectors) != len(items):
            raise QdrantIndexError(
                f"the embedder returned {len(vectors)} vectors for {len(items)} items"
            )
        dimension = await self._ensure_collection(len(vectors[0]))
        points = [
            VectorPoint(
                id=_point_id(item.item_type, item.item_id),
                dense_vector=self._sized(vector, dimension),
                payload=_payload(item),
            )
            for item, vector in zip(items, vectors, strict=True)
        ]
        await self._assert_owns(items, [point.id for point in points])
        await _wrapped(
            "write the items",
            lambda: self._vector_db.upsert_points(
                collection_name=self._collection, points=points
            ),
        )

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        wanted = list(dict.fromkeys(item_id for item_id in item_ids if item_id))
        if not wanted:
            return
        exists = await _wrapped(
            "check the collection",
            lambda: self._vector_db.collection_exists(self._collection),
        )
        if not exists:
            return  # nothing was ever indexed here, so nothing is owned either
        # No pre-read: the delete filter below is already pinned to the scopes
        # this caller owns, so ids belonging to someone else are left alone by
        # construction rather than by a check-then-delete race.
        must: dict[str, FilterValue] = {
            _ORG_FIELD: scope.org_id,
            "metadata.user_id": scope.user_id,
            "metadata.item_id": _any_of(wanted),
        }
        if scope.agent_id is not None:
            # scope_owns: an agent erases what it wrote, never the user's
            # shared memory.
            must["metadata.agent_scope"] = scope.agent_id
        doomed = await _wrapped(
            "build the delete filter",
            lambda: self._vector_db.filter_collection(must=must),
        )
        await _wrapped(
            "delete the items",
            lambda: self._vector_db.delete_points(
                collection_name=self._collection, filter=doomed
            ),
        )

    # ------------------------------------------------------------------
    # Read
    # ------------------------------------------------------------------

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        if limit <= 0 or not item_types:
            return []
        dense = await _wrapped(
            "embed the query", lambda: self._embedder.aembed_query(query)
        )
        dimension = await self._ensure_collection(len(dense))
        _ = self._sized(dense, dimension)
        must: dict[str, FilterValue] = {
            _ORG_FIELD: scope.org_id,
            "metadata.user_id": scope.user_id,
            "metadata.item_type": _any_of(item_type.value for item_type in item_types),
            # Server-side, in MUST alone: a SHOULD clause next to a MUST is
            # optional on some providers, which would admit another agent's
            # private memory.
            "metadata.agent_scope": _agent_scope_filter(scope),
        }
        if as_of is None:
            must["metadata.status"] = _STATUS_CURRENT
        filter_expression = await _wrapped(
            "build the search filter",
            lambda: self._vector_db.filter_collection(must=must),
        )
        request = HybridSearchRequest(
            dense_query=dense,
            filter=filter_expression,
            limit=limit,
            with_payload=True,
        )
        batches = await _wrapped(
            "search the collection",
            lambda: self._vector_db.query_nearest_points(self._collection, [request]),
        )
        hits: list[IndexHit] = []
        for result in batches[0] if batches else []:
            item_type = _item_type_of(result.payload)
            item_id = _text_field(result.payload, "item_id")
            if item_type is None or item_id is None:
                continue  # a point carrying none of our fields is not ours
            if as_of is not None and not _current_at(result.payload, item_type, as_of):
                continue
            # Only the order is used by fusion, so the store's own score stands.
            hits.append(
                IndexHit(item_type=item_type, item_id=item_id, score=result.score)
            )
        return hits[:limit]

    # ------------------------------------------------------------------
    # Collection lifecycle
    # ------------------------------------------------------------------

    def _get_lock(self) -> asyncio.Lock:
        # Built on first use: a lock made in __init__ can bind a loop the
        # caller has not started yet.
        if self._lock is None:
            self._lock = asyncio.Lock()
        return self._lock

    async def _ensure_collection(self, dimension: int) -> int:
        """Create the collection at `dimension` once, then only compare.

        A collection of another dimension is an error, never a re-create: the
        points in it are the user's memory.
        """
        if self._ready:
            return self._confirmed(dimension)
        async with self._get_lock():
            if self._ready:
                return self._confirmed(dimension)
            exists = await _wrapped(
                "check the collection",
                lambda: self._vector_db.collection_exists(self._collection),
            )
            if exists:
                info = await _wrapped(
                    "read the collection",
                    lambda: self._vector_db.get_collection_info(self._collection),
                )
                stored = info.dense_dimension
                if stored is not None and stored != dimension:
                    raise DimensionMismatch(self._mismatch(stored, dimension))
            else:
                config = CollectionConfig(
                    embedding_size=dimension,
                    # Dense-only channel: the lexical leg is its own channel,
                    # so a sparse index here would cost disk for no query.
                    enable_sparse=False,
                )
                await _wrapped(
                    "create the collection",
                    lambda: self._vector_db.create_collection(
                        collection_name=self._collection, config=config
                    ),
                )
            self._dimension = dimension
            self._ready = True
            return dimension

    def _confirmed(self, dimension: int) -> int:
        if self._dimension != dimension:
            raise DimensionMismatch(self._mismatch(self._dimension, dimension))
        return dimension

    def _sized(self, vector: Sequence[float], dimension: int) -> list[float]:
        if len(vector) != dimension:
            raise DimensionMismatch(
                f"one vector is {len(vector)}-dimension but the collection "
                f"{self._collection!r} stores {dimension}"
            )
        return [float(value) for value in vector]

    def _mismatch(self, stored: int | None, wanted: int) -> str:
        return (
            f"collection {self._collection!r} stores {stored}-dimension vectors "
            f"but the embedder produces {wanted}; refusing to touch it, since "
            "recreating the collection would drop every remembered item"
        )

    async def _assert_owns(
        self, items: Sequence[IndexedItem], point_ids: Sequence[str]
    ) -> None:
        stored = await _wrapped(
            "read the items being replaced",
            lambda: self._vector_db.retrieve_points(self._collection, list(point_ids)),
        )
        by_id = {point.id: point for point in stored}
        for item, point_id in zip(items, point_ids, strict=True):
            point = by_id.get(point_id)
            if point is None:
                continue
            owner = _stored_scope(point.payload)
            if owner is None or not scope_owns(item.scope, owner):
                # An id is global: accepting this write would silently move
                # another owner's record.
                raise OwnershipError(item.item_id)


async def _wrapped[T](what: str, work: Callable[[], Awaitable[T]]) -> T:
    """Await one store or embedder call, naming it in the failure."""
    try:
        return await work()
    except (OwnershipError, QdrantIndexError):
        raise
    except Exception as exc:
        raise QdrantIndexError(f"the weftmem dense index could not {what}") from exc


def _point_id(item_type: ItemType, item_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, f"{item_type.value}:{item_id}"))


def _payload(item: IndexedItem) -> dict[str, object]:
    metadata: dict[str, object] = {
        # orgId, not org_id: the host's filters and delete guards pin this path.
        "orgId": item.scope.org_id,
        "user_id": item.scope.user_id,
        "agent_id": item.scope.agent_id,
        # The comparable form of the column above: a filter cannot ask for a
        # null, but it can ask for one shared marker.
        "agent_scope": item.scope.agent_id or _SHARED_AGENT,
        "item_type": item.item_type.value,
        "item_id": item.item_id,
        "status": _STATUS_CURRENT if item.current else _STATUS_SUPERSEDED,
        "text": item.text,
        "valid_from": _iso(item.valid_from),
        "valid_to": _iso(item.valid_to),
        "occurred_at": _iso(item.occurred_at),
    }
    return {"page_content": item.text, "metadata": metadata}


def _any_of(values: Iterable[str]) -> list[str | int | float | bool]:
    """A filter value matching any of `values`.

    Spelled out element by element: the filter's list type is invariant, so a
    plain ``list[str]`` is not one of its members.
    """
    any_of: list[str | int | float | bool] = []
    any_of.extend(values)
    return any_of


def _agent_scope_filter(scope: Scope) -> str | list[str | int | float | bool]:
    """What the agent column must say for `scope` to read a record: a user
    without an agent reads only shared memory, an agent also its own."""
    if scope.agent_id is None:
        return _SHARED_AGENT
    return [scope.agent_id, _SHARED_AGENT]


def _meta(payload: Mapping[str, object]) -> Mapping[str, object]:
    raw = payload.get("metadata")
    if isinstance(raw, dict):
        return cast("Mapping[str, object]", raw)
    return {}


def _text_field(payload: Mapping[str, object], name: str) -> str | None:
    value = _meta(payload).get(name)
    return value if isinstance(value, str) and value else None


def _item_type_of(payload: Mapping[str, object]) -> ItemType | None:
    value = _meta(payload).get("item_type")
    if not isinstance(value, str):
        return None
    try:
        return ItemType(value)
    except ValueError:
        return None


def _stored_scope(payload: Mapping[str, object]) -> Scope | None:
    """The scope a stored point declares; None when it declares none."""
    metadata = _meta(payload)
    org_id = metadata.get("orgId")
    user_id = metadata.get("user_id")
    agent_id = metadata.get("agent_id")
    if not isinstance(org_id, str) or not org_id.strip():
        return None
    if not isinstance(user_id, str) or not user_id.strip():
        return None
    if agent_id is not None and not isinstance(agent_id, str):
        return None
    return Scope(org_id=org_id, user_id=user_id, agent_id=agent_id or None)


def _iso(moment: datetime | None) -> str | None:
    # Stored as text: a payload a person can read, and the one form every
    # store keeps unchanged.
    return moment.isoformat() if moment is not None else None


def _moment(payload: Mapping[str, object], name: str) -> datetime | None:
    value = _meta(payload).get(name)
    if not isinstance(value, str):
        return None
    try:
        return datetime.fromisoformat(value)
    except ValueError:
        return None


def _current_at(
    payload: Mapping[str, object], item_type: ItemType, as_of: datetime
) -> bool:
    """Whether the item's event-time window contains `as_of`."""
    if item_type is ItemType.TURN:
        occurred = _moment(payload, "occurred_at")
        return occurred is not None and occurred <= as_of
    starts = _moment(payload, "valid_from")
    ends = _moment(payload, "valid_to")
    return (starts is None or starts <= as_of) and (ends is None or as_of < ends)
