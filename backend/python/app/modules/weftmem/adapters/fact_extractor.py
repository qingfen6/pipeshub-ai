# pyright: reportUnknownMemberType=false, reportUnknownVariableType=false
"""Turn content items into Hindsight-style facts, in WeftMem's shape.

The unit is the content item (`RetainItem`, Hindsight's `RetainContent`), and
the entry point is Hindsight's own `extract_facts_from_contents`: it chunks each
item at `retain_chunk_size`, shows each chunk its neighbours when
`retain_chunk_context_tokens` is set, extracts, and then does what a caller
must not skip -- orders the facts in time, reads dates in the item's zone and
rejects year-1/9999 placeholders, resolves causal references, tags and scopes.
This adapter only maps its result onto WeftMem's `Fact`, which also needs a
scope, ids, source turns and a creation time. Nothing is interpreted: the
dimension-bearing text is kept verbatim because it is what recall matches and
what the note shows.

Failures are not retried here. Upstream retries inside the provider (transport)
and inside the chunk call (malformed facts) and says a third layer only
multiplies wasted calls (`fact_extraction.py`, "Adding a third retry layer").
A failed item raises, because an item that silently yields no facts looks like
content that said nothing memorable.
"""

from __future__ import annotations

import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, cast

from app.modules.weftmem.adapters.entity_resolution import (
    resolve_entities,
    resolve_entities_across_batches,
)
from app.modules.weftmem.adapters.hindsight_config import HindsightRetainConfig
from app.modules.weftmem.models import Fact, FactKind, RetainItem, Scope
from app.modules.weftmem.vendor.hindsight.retain import fact_extraction
from app.modules.weftmem.vendor.hindsight.retain.types import (
    ExtractedFact,
    ExtractionResult,
    RetainContent,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.ports import MemoryStore
    from app.modules.weftmem.vendor.hindsight.llm_interface import LLMInterface

__all__ = ["FactExtractor"]

#: The vendored module sits outside pyright's scope (pyproject excludes it), so
#: its signature arrives partially unknown; the shape we rely on is stated once,
#: here: (contents, llm, config) -> ExtractionResult.
_Extract = Callable[..., Awaitable[ExtractionResult]]
_extract_facts_from_contents: _Extract = cast(
    "_Extract", fact_extraction.extract_facts_from_contents
)

# A fixed namespace keeps fact ids a pure function of where a fact was read
# (document, chunk, position), so re-extracting the same document with the
# same answer replaces its facts instead of duplicating them.
_FACT_NAMESPACE = uuid.UUID("6f9a1d4e-2b3c-5d7e-8f90-1a2b3c4d5e6f")


class FactExtractor:
    """`ports.Extractor` over Hindsight's vendored fact extraction."""

    def __init__(
        self,
        llm: LLMInterface,
        config: HindsightRetainConfig | None = None,
        *,
        now: datetime | None = None,
        entity_store: MemoryStore | None = None,
    ) -> None:
        super().__init__()
        self._llm = llm
        self._config = config or HindsightRetainConfig()
        # Injectable only so tests can assert on a stable created_at.
        self._created_at = now or datetime.now(UTC)
        self._entity_store = entity_store

    def bind_entity_store(self, store: MemoryStore) -> None:
        """Attach the engine's scoped registry after the extractor is built."""
        self._entity_store = store

    async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
        if not items:
            return []
        contents = [_retain_content(item, self._created_at) for item in items]
        result = await _extract_facts_from_contents(contents, self._llm, self._config)
        entities = (
            await resolve_entities_across_batches(
                self._entity_store, scope, [fact.entities for fact in result.facts]
            )
            if self._entity_store is not None
            else resolve_entities([fact.entities for fact in result.facts])
        )
        return self._to_facts(scope, items, result, entities)

    def _to_facts(
        self,
        scope: Scope,
        items: Sequence[RetainItem],
        result: ExtractionResult,
        entities: Sequence[tuple[str, ...]],
    ) -> list[Fact]:
        # Upstream numbers chunks across the whole batch; a fact's id must not
        # depend on what else was in the batch, so chunks are renumbered within
        # their own item.
        first_chunk: dict[int, int] = {}
        for chunk in result.chunks:
            current = first_chunk.get(chunk.content_index)
            if current is None or chunk.chunk_index < current:
                first_chunk[chunk.content_index] = chunk.chunk_index
        placed: list[tuple[str, int]] = []
        seen_in_chunk: dict[int, int] = {}
        for extracted in result.facts:
            ordinal = seen_in_chunk.get(extracted.chunk_index, 0)
            seen_in_chunk[extracted.chunk_index] = ordinal + 1
            local_chunk = extracted.chunk_index - first_chunk.get(
                extracted.content_index, extracted.chunk_index
            )
            document_id = items[extracted.content_index].document_id
            placed.append(
                (_fact_id(scope, document_id, local_chunk, ordinal), local_chunk)
            )

        facts: list[Fact] = []
        kept = {index for index, e in enumerate(result.facts) if e.fact_text.strip()}
        for index, extracted in enumerate(result.facts):
            if index not in kept:
                continue
            item = items[extracted.content_index]
            fact_id, local_chunk = placed[index]
            facts.append(
                _fact(
                    scope,
                    item,
                    extracted,
                    fact_id=fact_id,
                    entities=entities[index],
                    chunk_index=local_chunk,
                    caused_by=tuple(
                        placed[r.target_fact_index][0]
                        for r in extracted.causal_relations
                        # A relation into a dropped fact points at nothing.
                        if r.target_fact_index in kept
                    ),
                    created_at=self._created_at,
                )
            )
        return facts


def _retain_content(item: RetainItem, now: datetime) -> RetainContent:
    """The item as upstream's `_build_contents` would build it: an item with no
    date is read as happening now, and says so."""
    return RetainContent(
        content=item.content,
        context=item.context,
        event_date=item.event_date or now,
        event_date_defaulted=item.event_date is None,
        metadata=dict(item.metadata),
        context_before=item.context_before,
        context_after=item.context_after,
    )


def _fact_id(scope: Scope, document_id: str, chunk_index: int, ordinal: int) -> str:
    owner = f"{scope.org_id}/{scope.user_id}/{scope.agent_id}"
    return str(
        uuid.uuid5(_FACT_NAMESPACE, f"{owner}/{document_id}/{chunk_index}/{ordinal}")
    )


def _fact(
    scope: Scope,
    item: RetainItem,
    extracted: ExtractedFact,
    *,
    fact_id: str,
    entities: tuple[str, ...],
    chunk_index: int,
    caused_by: tuple[str, ...],
    created_at: datetime,
) -> Fact:
    valid_from = extracted.occurred_start
    valid_to = extracted.occurred_end
    if valid_from is not None and valid_to is not None and valid_to < valid_from:
        # A model's reversed range is an unknown end, not a reason to lose the
        # fact: `Fact` refuses a window that closes before it opens.
        valid_to = None
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=(
            FactKind.EXPERIENCE
            if extracted.fact_type == "experience"
            else FactKind.WORLD
        ),
        text=extracted.fact_text,
        entities=entities,
        valid_from=valid_from,
        valid_to=valid_to,
        created_at=created_at,
        source_turn_ids=item.source_turn_ids,
        document_id=item.document_id,
        chunk_index=chunk_index,
        mentioned_at=extracted.mentioned_at,
        caused_by=caused_by,
    )
