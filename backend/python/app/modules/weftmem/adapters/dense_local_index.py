"""A dense retrieval channel that runs locally, for development and evaluation.

The production channel is Qdrant (`adapters/qdrant_index.py`), which needs a
server. This one keeps vectors in the process and serves the same `SearchIndex`
contract, so a recall experiment can compare lexical against semantic without
standing up a vector database — the case that matters here, because the
measured failure is a fact that exists but ranks 181st for a question phrased
differently.

The encoder is loaded on first use: importing `sentence_transformers` costs
seconds and a recall-free process should not pay for it.
"""

from __future__ import annotations

import asyncio
import logging
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any

from app.modules.weftmem.models import ItemType, Scope, scope_owns
from app.modules.weftmem.ports import IndexedItem, IndexHit

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

__all__ = ["DenseLocalIndex"]

logger = logging.getLogger(__name__)

#: bge-small is 130MB and already in the local HF cache; it is the encoder the
#: evaluation uses, so a result measured here maps onto the production model
#: choice rather than onto a different one.
DEFAULT_MODEL = "BAAI/bge-small-en-v1.5"


@dataclass(frozen=True, slots=True)
class _Stored:
    item: IndexedItem
    vector: tuple[float, ...]


class DenseLocalIndex:
    """Cosine search over an in-process vector table."""

    def __init__(self, model: str = DEFAULT_MODEL, *, device: str = "cpu") -> None:
        self._model_name = model
        self._device = device
        self._encoder: Any | None = None
        self._items: dict[tuple[ItemType, str], _Stored] = {}
        self._lock = asyncio.Lock()

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        if not items:
            return
        vectors = await self._encode([item.text for item in items])
        for item, vector in zip(items, vectors, strict=True):
            key = (item.item_type, item.item_id)
            stored = self._items.get(key)
            if stored is not None and stored.item.scope != item.scope:
                raise PermissionError(
                    f"{item.item_type.value} {item.item_id} is indexed under another scope"
                )
            self._items[key] = _Stored(item=item, vector=vector)

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        wanted = set(item_ids)
        for key in [
            key
            for key, stored in self._items.items()
            if key[1] in wanted and scope_owns(scope, stored.item.scope)
        ]:
            del self._items[key]

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        if limit <= 0 or not query.strip() or not self._items:
            return []
        candidates = [
            stored
            for stored in self._items.values()
            if stored.item.item_type in item_types
            and stored.item.scope == scope
            and _visible(stored.item, as_of)
        ]
        if not candidates:
            return []
        (query_vector,) = await self._encode([query])
        scored = [
            (
                sum(a * b for a, b in zip(query_vector, stored.vector, strict=True)),
                stored.item,
            )
            for stored in candidates
        ]
        scored.sort(key=lambda pair: pair[0], reverse=True)
        return [
            IndexHit(item_type=item.item_type, item_id=item.item_id, score=score)
            for score, item in scored[:limit]
        ]

    async def _encode(self, texts: Sequence[str]) -> list[tuple[float, ...]]:
        encoder = await self._get_encoder()
        # Encoding is CPU-bound: run it off the event loop so a write batch does
        # not stall recall for other conversations in the same process.
        raw = await asyncio.to_thread(
            encoder.encode, list(texts), normalize_embeddings=True
        )
        return [tuple(float(value) for value in row) for row in raw]

    async def _get_encoder(self) -> Any:  # noqa: ANN401 - third-party model, no stubs
        async with self._lock:
            if self._encoder is None:
                from sentence_transformers import SentenceTransformer

                logger.info("weftmem dense index: loading %s", self._model_name)
                self._encoder = await asyncio.to_thread(
                    SentenceTransformer, self._model_name, device=self._device
                )
            return self._encoder


def _visible(item: IndexedItem, as_of: datetime | None) -> bool:
    """Same visibility rule the other channels apply: `as_of=None` reads the
    current version, a moment reads the event-time window that contains it."""
    if as_of is None:
        return item.current
    if item.valid_from is not None and item.valid_from > as_of:
        return False
    return not (item.valid_to is not None and item.valid_to <= as_of)
