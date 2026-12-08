"""Cross-encoder reranking for recall, run locally.

Lexical and dense scores both compare a question to a passage *separately*; a
cross-encoder reads the pair together, which is what "What animal do both Nate
and Joanna like?" needs against the fact "Nate has had turtles for 3 years".
Measured on conv-42, the fact holding the gold answer ranked between 121st and
181st of 191 under BM25, so ordering — not budget — is what loses it.

The reranker only *orders and truncates* the fused hits; it never changes their
scores, because those scores are the record of why a hit was a candidate at all.
A failing reranker is fail-open: the caller keeps the fused order.
"""

from __future__ import annotations

import asyncio
import logging
import math
from typing import TYPE_CHECKING, Any

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.models import RecallHit

__all__ = ["CrossEncoderReranker"]

logger = logging.getLogger(__name__)

#: Already in the local HF cache; a cross-encoder this size reranks ~40 short
#: passages in well under a second on CPU.
DEFAULT_MODEL = "hindsight-ai/hs-rerank-1"


class CrossEncoderReranker:
    def __init__(
        self, model: str = DEFAULT_MODEL, *, device: str = "cpu", batch_size: int = 32
    ) -> None:
        self._model_name = model
        self._device = device
        self._batch_size = batch_size
        self._model: Any | None = None
        self._lock = asyncio.Lock()

    async def rerank(
        self, query: str, hits: Sequence[RecallHit], *, top_n: int
    ) -> list[RecallHit]:
        """Best `top_n` hits for `query`, keeping fused order as the tie-break.

        Always scores: a list no longer than `top_n` is still reordered, since a
        caller with a large `top_n` (a big token budget) wants the ordering, not
        a silent passthrough."""
        if not hits or not query.strip():
            return list(hits)
        model = await self._get_model()
        pairs = [(query, hit.text) for hit in hits]
        scores: Any = await asyncio.to_thread(
            model.predict, pairs, batch_size=self._batch_size
        )
        raw = [float(scores[index]) for index in range(len(hits))]
        raw = [score if math.isfinite(score) else 0.0 for score in raw]
        calibrated = bool(raw) and min(raw) >= 0.0 and max(raw) <= 1.0
        normalized = (
            raw
            if calibrated
            else [
                1.0 / (1.0 + math.exp(-max(min(score, 80.0), -80.0))) for score in raw
            ]
        )
        order = sorted(range(len(hits)), key=lambda index: (-raw[index], index))
        return [
            hits[index].model_copy(
                update={
                    "rerank_score": raw[index],
                    "rerank_normalized": normalized[index],
                }
            )
            for index in order[:top_n]
        ]

    async def _get_model(self) -> Any:  # noqa: ANN401 - third-party model, no stubs
        async with self._lock:
            if self._model is None:
                from sentence_transformers import CrossEncoder

                logger.info("weftmem rerank: loading %s", self._model_name)
                self._model = await asyncio.to_thread(
                    CrossEncoder, self._model_name, device=self._device
                )
            return self._model
