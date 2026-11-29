"""B3': PipesHub's own ingest-and-retrieve stack, with WeftMem out of the path.

Each session becomes document text, is embedded with the product's embedder
and written to a Qdrant collection through the product's vector-db provider.
Answering runs the product's hybrid search (dense + text, RRF) under the same
org/user filter the product applies, then hands the hit text to the same
answer prompt `naive` and `weftmem` use.
"""

from __future__ import annotations

import re
import uuid
from typing import TYPE_CHECKING, Protocol

from evals.weftmem.harness.llm import DEFAULT_ANSWER_MODEL
from evals.weftmem.harness.systems import (
    AnswerResult,
    _Answering,
    _with_evidence,
    eval_scope,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from evals.weftmem.harness.llm import ChatClient
    from evals.weftmem.schema import EvalEpisode, EvalQuestion, EvalSession, EvalTurn

__all__ = [
    "DEFAULT_RETRIEVAL_K",
    "PipesHubNativeSystem",
    "build_payload",
    "chunk_session",
    "collection_name",
    "render_turns",
]

DEFAULT_RETRIEVAL_K = 8
_EMBED_BATCH = 64
_BLOCK_HEADER = "Retrieved passages:"
_POINT_NS = uuid.UUID("6f1c1c0e-3b0a-4f55-9a52-2f0b7d3c9e11")


class _Embedder(Protocol):
    async def aembed_documents(self, texts: list[str]) -> list[list[float]]: ...

    async def aembed_query(self, text: str) -> list[float]: ...


def collection_name(episode_id: str) -> str:
    return "eval_" + re.sub(r"[^A-Za-z0-9_]+", "_", episode_id)


def render_turns(turns: Sequence[EvalTurn]) -> str:
    """One line per turn, the same shape `naive` renders."""
    return "\n".join(
        f"- ({t.occurred_at.date().isoformat()}, {t.speaker}) {t.text}" for t in turns
    )


def chunk_session(
    session: EvalSession, chunk_turns: int
) -> list[tuple[int, list[EvalTurn]]]:
    """0 keeps the session whole; N>0 cuts every N turns, no overlap."""
    turns = list(session.turns)
    if not turns:
        return []
    if chunk_turns <= 0:
        return [(0, turns)]
    return [
        (i // chunk_turns, turns[i : i + chunk_turns])
        for i in range(0, len(turns), chunk_turns)
    ]


def build_payload(
    episode_id: str, session_id: str, chunk_index: int, turns: Sequence[EvalTurn]
) -> dict[str, object]:
    scope = eval_scope(episode_id)
    text = render_turns(turns)
    return {
        "page_content": text,
        "metadata": {
            "orgId": scope.org_id,
            "user_id": scope.user_id,
            "session_id": session_id,
            "chunk_index": chunk_index,
            "turn_ids": [t.turn_id for t in turns],
            "text": text,
        },
    }


class PipesHubNativeSystem:
    name = "pipeshub"

    def __init__(
        self,
        client: ChatClient,
        *,
        model: str = DEFAULT_ANSWER_MODEL,
        chunk_turns: int = 0,
        retrieval_k: int = DEFAULT_RETRIEVAL_K,
        keep_collections: bool = False,
        provider: object | None = None,
        embedder: _Embedder | None = None,
    ) -> None:
        self._answering = _Answering(client, model)
        self._chunk_turns = chunk_turns
        self._k = retrieval_k
        self._keep = keep_collections
        self._provider = provider
        self._embedder = embedder
        self._collection: str | None = None
        self._episode_id: str | None = None
        self._owned: list[str] = []

    async def _backend(self) -> tuple[object, _Embedder]:
        if self._provider is not None and self._embedder is not None:
            return self._provider, self._embedder
        # Same construction the query service uses; imported here so the
        # offline tests and --dry-run never load the product container.
        from app.agents.agent_loop.weftmem_wiring import _build_embedder
        from app.containers.query import QueryAppContainer
        from app.services.vector_db.vector_db_provider_factory import (
            VectorDBProviderFactory,
        )

        container = QueryAppContainer.init("query_service")
        config_service = container.config_service()
        logger = container.logger()
        self._provider = await VectorDBProviderFactory.create_provider(
            logger=logger, config_service=config_service
        )
        self._embedder = await _build_embedder(config_service)
        return self._provider, self._embedder

    async def ingest(self, episode: EvalEpisode) -> None:
        from app.services.vector_db.models import CollectionConfig, VectorPoint

        provider, embedder = await self._backend()
        name = collection_name(episode.episode_id)
        self._collection, self._episode_id = name, episode.episode_id

        chunks: list[tuple[str, int, list[EvalTurn]]] = []
        for session in episode.sessions:
            chunks.extend(
                (session.session_id, idx, turns)
                for idx, turns in chunk_session(session, self._chunk_turns)
            )
        payloads = [
            build_payload(episode.episode_id, sid, idx, turns)
            for sid, idx, turns in chunks
        ]
        vectors: list[list[float]] = []
        for start in range(0, len(payloads), _EMBED_BATCH):
            batch = [str(p["page_content"]) for p in payloads[start : start + _EMBED_BATCH]]
            vectors.extend(await embedder.aembed_documents(batch))
        if not vectors:
            return

        if await provider.collection_exists(name):  # type: ignore[attr-defined]
            await provider.delete_collection(name)  # type: ignore[attr-defined]
        await provider.create_collection(  # type: ignore[attr-defined]
            name,
            CollectionConfig(embedding_size=len(vectors[0]), enable_sparse=False),
        )
        self._owned.append(name)
        points = [
            VectorPoint(
                id=str(
                    uuid.uuid5(_POINT_NS, f"{name}:{sid}:{idx}")
                ),
                dense_vector=vec,
                payload=payload,
            )
            for (sid, idx, _), vec, payload in zip(chunks, vectors, payloads, strict=True)
        ]
        await provider.upsert_points(name, points)  # type: ignore[attr-defined]

    async def answer(self, question: EvalQuestion) -> AnswerResult:
        from app.services.vector_db.models import FusionMethod, HybridSearchRequest

        if self._collection is None or self._episode_id is None:
            raise RuntimeError("pipeshub.answer called before ingest")
        provider, embedder = await self._backend()
        scope = eval_scope(self._episode_id)
        flt = await provider.filter_collection(  # type: ignore[attr-defined]
            must={"metadata.orgId": scope.org_id, "metadata.user_id": scope.user_id}
        )
        dense = await embedder.aembed_query(question.question)
        request = HybridSearchRequest(
            dense_query=dense,
            text_query=question.question,
            filter=flt,
            limit=self._k,
            fusion_method=FusionMethod.RRF,
            with_payload=True,
        )
        [results] = await provider.query_nearest_points(  # type: ignore[attr-defined]
            self._collection, [request]
        )
        texts: list[str] = []
        recalled: list[str] = []
        for hit in results:
            meta = hit.payload.get("metadata") or {}
            texts.append(str(meta.get("text", "")))
            recalled.extend(str(t) for t in meta.get("turn_ids", []))
        block = _BLOCK_HEADER + "\n\n" + "\n\n".join(texts) if texts else None
        produced = await self._answering.complete(
            question.question, block, tuple(dict.fromkeys(recalled))
        )
        return _with_evidence(produced, question)

    async def close(self) -> None:
        if self._keep or self._provider is None:
            return
        for name in self._owned:
            await self._provider.delete_collection(name)  # type: ignore[attr-defined]
        self._owned.clear()
