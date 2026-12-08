"""WeftMem engine: write turns, recall memory. Storage comes in through ports."""

from __future__ import annotations

import asyncio
import logging
import math
import time
from datetime import UTC, datetime
from types import MappingProxyType
from typing import TYPE_CHECKING

from app.modules.weftmem.fusion import Fused, interleave, pack, rrf
from app.modules.weftmem.models import (
    CANDIDATES_PER_CHANNEL,
    Channel,
    Fact,
    FactStatus,
    ForgetReport,
    ItemType,
    RebuildReport,
    RecallHit,
    RecallQuery,
    RecallResult,
    RetainItem,
    Role,
    Scope,
    Turn,
    WriteAck,
)
from app.modules.weftmem.ports import IndexedItem, Reranker

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable, Mapping, Sequence
    from datetime import datetime

    from app.modules.weftmem.ports import (
        Extractor,
        IndexHit,
        MemoryStore,
        SearchIndex,
    )

__all__ = ["WeftMemEngine", "estimate_tokens"]

logger = logging.getLogger(__name__)


def estimate_tokens(text: str) -> int:
    # Same heuristic as agent_loop_lib.core.tokens (4 chars per token), kept
    # local so the engine does not import the agent loop. CJK runs about one
    # token per character, so this undercounts Chinese; packing stays
    # conservative by charging CJK characters one token each.
    cjk = sum(
        1 for ch in text if "\u2e80" <= ch <= "\u9fff" or "\uac00" <= ch <= "\ud7af"
    )
    return cjk + (len(text) - cjk + 3) // 4


#: Facts are dense and self-contained; turns keep the wording an answer may
#: need verbatim. Left to a single greedy fill, facts take over: measured on
#: conv-42, 26-37 of every 40-70 hits were facts, and the note (1,750 tokens)
#: ended up almost all facts -- the dialogue line holding the answer was cut.
#: This reserves the rest of the budget for turns, computed from the actual
#: numbers rather than guessed.
FACT_BUDGET_SHARE = 0.6

#: How many fused hits reach the cross-encoder. Wide enough to fill a note (40
#: hits of ~40 tokens each fills a 2,000-token budget), narrow enough that
#: reranking that many pairs stays well under a second on CPU.
RERANK_TOP_N = 40

#: Items sent to the indexes per call while rebuilding: a dense channel embeds
#: each batch, so this bounds memory without making a rebuild chatty.
REBUILD_BATCH = 256


class WeftMemEngine:
    def __init__(
        self,
        store: MemoryStore,
        channels: Mapping[Channel, SearchIndex],
        *,
        count_tokens: Callable[[str], int] = estimate_tokens,
        reranker: Reranker | None = None,
        rerank_top_n: int = RERANK_TOP_N,
        fact_budget_share: float = FACT_BUDGET_SHARE,
        extractor: Extractor | None = None,
    ) -> None:
        super().__init__()
        if not channels:
            raise ValueError("at least one retrieval channel is required")
        self._store = store
        self._channels = dict(channels)
        self._count_tokens = count_tokens
        # Optional: without one, recall is exactly what fusion produced.
        self._reranker = reranker
        self._rerank_top_n = rerank_top_n
        self._fact_budget_share = fact_budget_share
        # Optional: without one, the engine remembers turns verbatim and
        # `retain` is unavailable.
        self._extractor = extractor
        # The lexical index lives in this process's memory, so after a restart it
        # is empty while the store is not. Users whose lexical index has been
        # refilled from the store, and the refills in flight.
        self._lexical_ready: set[tuple[str, str]] = set()
        self._lexical_restores: dict[tuple[str, str], asyncio.Task[None]] = {}

    @property
    def store(self) -> MemoryStore:
        """System of record used by adapters that need the same scope registry."""
        return self._store

    async def retain(
        self,
        scope: Scope,
        items: Sequence[RetainItem],
        *,
        extractor: Extractor | None = None,
    ) -> WriteAck:
        """Read content items for facts and remember them.

        The entry point Hindsight's `retain_batch` has: items in, facts out.
        Extraction runs first and may raise; nothing is written until it has
        succeeded, so a failed call leaves the store as it was.
        """
        # The engine is built once per process but a model is chosen per
        # request, so a caller may bring its own extractor for one call.
        reader = extractor or self._extractor
        if reader is None:
            raise RuntimeError(
                "no extractor: build the engine with one or pass one to retain"
            )
        if not items:
            return WriteAck(turn_ids=())
        facts = await reader.extract(scope, items)
        ack = await self.write_facts(facts)
        # Replace, not append: Hindsight's default `update_mode` deletes what a
        # document produced before it stores the new extraction. The new facts
        # are already written, so a failure above never leaves a document
        # empty; ids are a function of (document, chunk, position), so facts
        # that came out the same were overwritten in place and only the ones
        # that no longer exist are removed.
        for document_id in dict.fromkeys(item.document_id for item in items):
            stale = await self._store.delete_document(
                scope,
                document_id,
                keep={f.fact_id for f in facts if f.document_id == document_id},
            )
            if stale:
                outcomes = await asyncio.gather(
                    *(index.delete(scope, stale) for index in self._channels.values()),
                    # A stale fact left in an index is unreachable: recall
                    # materializes from the store and skips what it lacks.
                    return_exceptions=True,
                )
                _ = self._log_index_failures("replace", outcomes)
        return ack

    async def backfill_turns(
        self,
        scope: Scope,
        turns: Sequence[Turn],
        *,
        extractor: Extractor | None = None,
        context: str = "",
    ) -> WriteAck:
        """Extract user-turns that do not yet have facts in this scope.

        Each turn is a stable document of its own, so a rerun only replaces that
        turn's extraction and cannot erase facts from earlier backfill batches.
        Stored turns and facts are read through the same scope boundary as recall;
        turns already cited by any fact version are skipped.
        """
        if not turns:
            return WriteAck(turn_ids=())
        if any(turn.scope != scope for turn in turns):
            raise ValueError("all backfill turns must belong to the requested scope")
        stored_turns, facts = await self._store.owned(scope)
        stored = {turn.turn_id: turn for turn in stored_turns}
        represented = {turn_id for fact in facts for turn_id in fact.source_turn_ids}
        candidates: list[Turn] = []
        seen: set[str] = set()
        for turn in turns:
            if turn.turn_id in seen:
                continue
            seen.add(turn.turn_id)
            persisted = stored.get(turn.turn_id)
            if persisted is None:
                continue
            if persisted != turn:
                raise ValueError(
                    f"backfill turn {turn.turn_id} differs from stored content"
                )
            if turn.role is Role.USER and turn.turn_id not in represented:
                candidates.append(turn)
        items = [
            RetainItem(
                content=f"{turn.speaker}: {turn.text}",
                document_id=f"backfill:turn:{turn.turn_id}",
                source_turn_ids=(turn.turn_id,),
                context=context or f"chat turn from {turn.speaker}",
                event_date=turn.occurred_at,
            )
            for turn in candidates
            if turn.text.strip()
        ]
        if not items:
            return WriteAck(turn_ids=())
        ack = await self.retain(scope, items, extractor=extractor)
        return WriteAck(
            turn_ids=tuple(
                turn_id for item in items for turn_id in item.source_turn_ids
            ),
            fact_ids=ack.fact_ids,
        )

    async def get_turns(self, scope: Scope, turn_ids: Sequence[str]) -> list[Turn]:
        """Verbatim turns visible to `scope`, in request order."""
        return await self._store.get_turns(scope, turn_ids)

    async def get_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[Fact]:
        """Facts and observations visible to `scope`, in request order."""
        return await self._store.get_facts(scope, fact_ids)

    async def pending_consolidation(self, scope: Scope, *, limit: int) -> list[Fact]:
        """Facts consolidation has not read yet, oldest event time first."""
        return await self._store.unconsolidated(scope, limit=limit)

    async def mark_consolidated(
        self, scope: Scope, facts: Sequence[Fact], at: datetime | None
    ) -> None:
        """Record that consolidation has read `facts`, or with `at=None` that it
        has not: queue them again. The facts' text and index entries are
        unchanged, so only the store is written."""
        for fact in facts:
            if fact.scope != scope:
                raise ValueError("a fact of another scope cannot be marked")
            await self._store.put_fact(fact.model_copy(update={"consolidated_at": at}))

    async def replace_fact(
        self, scope: Scope, old_fact_id: str, new_fact: Fact
    ) -> None:
        """Close `old_fact_id` and store `new_fact` as its successor: the store's
        compare-and-set, then both versions indexed. The old one stays
        searchable only as a past version, for `as_of` reads."""
        await self._store.supersede(scope, old_fact_id, new_fact)
        closed = await self._store.get_facts(scope, [old_fact_id])
        items = [_fact_item(f) for f in (*closed, new_fact)]
        outcomes = await asyncio.gather(
            *(index.upsert(items) for index in self._channels.values()),
            return_exceptions=True,
        )
        _ = self._log_index_failures("replace", outcomes)

    async def delete_facts(self, scope: Scope, fact_ids: Sequence[str]) -> list[str]:
        """Remove facts or observations `scope` owns, from the store and every
        index. A failing index is logged, not raised: recall materializes from
        the store, so what an index still holds is unreachable."""
        deleted = await self._store.delete_facts(scope, fact_ids)
        if deleted:
            outcomes = await asyncio.gather(
                *(index.delete(scope, deleted) for index in self._channels.values()),
                return_exceptions=True,
            )
            _ = self._log_index_failures("delete", outcomes)
        return deleted

    async def rebuild_index(self, scope: Scope) -> RebuildReport:
        """Index everything `scope` owns again, from the system of record.

        Indexes are derived data and a failed index write only costs recall
        (see `write_turns`), so this is what makes that bargain safe: after a
        model change or an outage the store is read and every channel is
        brought back in line. Unlike a write, a failure here is raised, because
        a rebuild that did not finish has not happened.
        """
        turns, facts = await self._store.owned(scope)
        items = [*(_turn_item(t) for t in turns), *(_fact_item(f) for f in facts)]
        for start in range(0, len(items), REBUILD_BATCH):
            batch = items[start : start + REBUILD_BATCH]
            outcomes = await asyncio.gather(
                *(index.upsert(batch) for index in self._channels.values()),
                return_exceptions=True,
            )
            failures = self._log_index_failures("rebuild", outcomes)
            if failures:
                raise failures[0]
        return RebuildReport(turns_indexed=len(turns), facts_indexed=len(facts))

    async def write_turns(self, turns: Sequence[Turn]) -> WriteAck:
        """Store verbatim turns and make them searchable. One call writes for
        one scope: mixing owners in a batch is almost always a caller bug that
        would otherwise surface later as a leak."""
        if not turns:
            return WriteAck(turn_ids=())
        if any(t.scope != turns[0].scope for t in turns):
            raise ValueError("all turns in one write must share a scope")
        await self._store.put_turns(turns)
        items = [_turn_item(t) for t in turns]
        outcomes = await asyncio.gather(
            *(index.upsert(items) for index in self._channels.values()),
            # The store is the system of record: once the turn is stored, a
            # failing index only loses recall until a rebuild, so it must not
            # fail the user's turn.
            return_exceptions=True,
        )
        _ = self._log_index_failures("write", outcomes)
        return WriteAck(turn_ids=tuple(t.turn_id for t in turns))

    async def write_facts(self, facts: Sequence[Fact]) -> WriteAck:
        """Store extracted facts and index them beside turns, so one query can
        rank both. A write never displaces an existing version: closing the
        previous one is `store.supersede`'s compare-and-set, because a plain
        write cannot tell a stale conflict decision from a fresh observation."""
        if not facts:
            return WriteAck(turn_ids=())
        if any(f.scope != facts[0].scope for f in facts):
            raise ValueError("all facts in one write must share a scope")
        for fact in facts:
            await self._store.put_fact(fact)
        items = [_fact_item(f) for f in facts]
        outcomes = await asyncio.gather(
            *(index.upsert(items) for index in self._channels.values()),
            # Same bargain as turns: the store is the system of record, so a
            # failing index costs recall, not the fact.
            return_exceptions=True,
        )
        _ = self._log_index_failures("write", outcomes)
        return WriteAck(turn_ids=(), fact_ids=tuple(f.fact_id for f in facts))

    async def forget(self, scope: Scope) -> ForgetReport:
        """Erase what `scope` owns from the store and every index. Unlike
        writes, an index failure here is raised: a forget that leaves text
        searchable has not happened, and the caller must retry."""
        turn_ids, fact_ids = await self._store.forget(scope)
        ids = [*turn_ids, *fact_ids]
        if ids:
            outcomes = await asyncio.gather(
                *(index.delete(scope, ids) for index in self._channels.values()),
                return_exceptions=True,
            )
            failures = self._log_index_failures("forget", outcomes)
            if failures:
                raise failures[0]
        return ForgetReport(turns_deleted=len(turn_ids), facts_deleted=len(fact_ids))

    def _log_index_failures(
        self, operation: str, outcomes: Sequence[object]
    ) -> list[Exception]:
        failures: list[Exception] = []
        for channel, outcome in zip(self._channels, outcomes, strict=True):
            if isinstance(outcome, BaseException) and not isinstance(
                outcome, Exception
            ):
                raise outcome  # cancellation must propagate, not be logged
            if isinstance(outcome, Exception):
                logger.warning(
                    "weftmem index %s failed on %s: %r",
                    operation,
                    channel.value,
                    outcome,
                )
                failures.append(outcome)
        return failures

    async def _ensure_lexical(self, scope: Scope) -> None:
        """Refill the lexical channel from the store once per user per process.

        Upstream's keyword search is a Postgres text index, so it survives a
        restart; here it is `InMemoryLexicalIndex`, which does not. Without this
        the channel is empty until something new is written, and recall quietly
        runs on the other channels only. Only the lexical channel is refilled:
        the dense channel is a persistent collection, and re-embedding to fill it
        is what `rebuild_index` is for.

        Fail-open: a refill that fails is logged and retried on the next recall;
        recall goes on without the channel meanwhile. The refill runs as its own
        task, so a recall that gives up waiting does not abandon it.
        """
        index = self._channels.get(Channel.LEXICAL)
        key = (scope.org_id, scope.user_id)
        if index is None or key in self._lexical_ready:
            return
        task = self._lexical_restores.get(key)
        if task is None:
            task = self._lexical_restores[key] = asyncio.ensure_future(
                self._restore_lexical(index, key)
            )
        try:
            await asyncio.shield(task)
        except asyncio.CancelledError:
            raise
        except Exception as exc:
            logger.warning("weftmem lexical restore skipped: %r", exc)

    async def _restore_lexical(self, index: SearchIndex, key: tuple[str, str]) -> None:
        started = time.perf_counter()
        try:
            # The user-level scope owns every agent's records of the user; the
            # index applies the reader's visibility rule when it searches.
            turns, facts = await self._store.owned(Scope(org_id=key[0], user_id=key[1]))
            items = [*(_turn_item(t) for t in turns), *(_fact_item(f) for f in facts)]
            for start in range(0, len(items), REBUILD_BATCH):
                await index.upsert(items[start : start + REBUILD_BATCH])
            self._lexical_ready.add(key)
            logger.info(
                "weftmem lexical index restored: %d turns, %d facts, %.2fs",
                len(turns),
                len(facts),
                time.perf_counter() - started,
            )
        finally:
            _ = self._lexical_restores.pop(key, None)

    async def recall(self, query: RecallQuery) -> RecallResult:
        await self._ensure_lexical(query.scope)
        rankings = await self._search_channels(query)
        if query.fusion == "interleave":
            # Upstream recalls this way, without the cross-encoder, to find
            # the near-identical twin (an existing observation to update):
            # the cross-encoder was measured burying it.
            fused = interleave(rankings)
        else:
            fused = rrf(rankings, boosts=query.channel_boosts)
        hits = await self._materialize(query, fused)
        if query.prefer_observations:
            hits = _prefer_observations(hits)
        if query.fusion == "rrf":
            hits = await self._maybe_rerank(query, hits)
            if query.combined_scoring:
                hits = _apply_combined_scoring(hits)
        kept, used = _pack_by_kind(hits, query.max_tokens, self._fact_budget_share)
        if query.max_hits is not None and len(kept) > query.max_hits:
            # A count ceiling on top of the token budget: the budget answers
            # "how much window", this answers "how many items". Past a point
            # more hits only dilute attention, and a caller that will rerank
            # wants a short, deliberate list.
            kept = kept[: query.max_hits]
            used = sum(hit.tokens for hit in kept)
        source_turns = (
            await self._source_turns(query, kept) if query.include_source_turns else []
        )
        return RecallResult(
            hits=tuple(kept),
            tokens_used=used,
            source_turns=tuple(source_turns),
            evidence_insufficient=not kept,
            candidates=MappingProxyType({c: len(r) for c, r in rankings.items()}),
        )

    async def _source_turns(
        self, query: RecallQuery, kept: Sequence[RecallHit]
    ) -> list[RecallHit]:
        """The verbatim turns the kept facts and observations were read from, in
        the order their hits rank, within their own token budget and apart from
        the hits' (upstream's `include_chunks`, which is likewise independent of
        `max_tokens`). A turn that is already a hit is not repeated; one too long
        for the room left is skipped, not the end of the list."""
        shown = {hit.item_id for hit in kept if hit.item_type is ItemType.TURN}
        wanted = list(
            dict.fromkeys(
                turn_id
                for hit in kept
                if hit.item_type is not ItemType.TURN
                for turn_id in hit.source_turn_ids
                if turn_id not in shown
            )
        )
        if not wanted or query.max_source_turn_tokens <= 0:
            return []
        turns = {t.turn_id: t for t in await self._store.get_turns(query.scope, wanted)}
        hits = [
            self._turn_hit(Fused(ItemType.TURN, turn_id, 0.0), turns[turn_id])
            for turn_id in wanted
            if turn_id in turns
            and (query.as_of is None or turns[turn_id].occurred_at <= query.as_of)
        ]
        chosen, _ = pack(hits, query.max_source_turn_tokens, lambda hit: hit.tokens)
        return chosen

    async def _maybe_rerank(
        self, query: RecallQuery, hits: list[RecallHit]
    ) -> list[RecallHit]:
        """Reorder the fused hits with a cross-encoder, or leave them alone.

        Fail-open: a reranker is an ordering improvement, so its failure must not
        turn into a recall failure — the fused order is still a valid answer.
        """
        if self._reranker is None or not hits:
            return hits
        try:
            return await self._reranker.rerank(
                query.query, hits, top_n=self._rerank_top_n
            )
        except Exception as exc:
            logger.warning("weftmem rerank skipped: %r", exc)
            return hits

    async def _search_channels(
        self, query: RecallQuery
    ) -> dict[Channel, list[IndexHit]]:
        limit = CANDIDATES_PER_CHANNEL[query.depth]
        channels = list(self._channels.items())
        results = await asyncio.gather(
            *(
                _timed(
                    channel,
                    index.search(
                        query.scope,
                        query.query,
                        limit=limit,
                        item_types=query.item_types,
                        as_of=query.as_of,
                    ),
                )
                for channel, index in channels
            ),
            return_exceptions=True,
        )
        rankings: dict[Channel, list[IndexHit]] = {}
        failures: list[BaseException] = []
        for (channel, _), result in zip(channels, results, strict=True):
            if isinstance(result, BaseException):
                if not isinstance(result, Exception):
                    raise result  # cancellation and the like are not channel faults
                # One slow or broken channel degrades recall instead of failing
                # the user's request; the others still rank.
                logger.warning("weftmem channel %s failed: %r", channel.value, result)
                failures.append(result)
                continue
            rankings[channel] = result
        if failures and not rankings:
            raise failures[0]
        return rankings

    async def _materialize(
        self, query: RecallQuery, fused: list[Fused]
    ) -> list[RecallHit]:
        """Load fused ids from the store and drop anything not current at
        `as_of`. The store re-applies the scope rule, so a channel that leaked
        an id from another scope still cannot surface its text."""
        fact_ids = [f.item_id for f in fused if f.item_type is not ItemType.TURN]
        turn_ids = [f.item_id for f in fused if f.item_type is ItemType.TURN]
        facts_list, turns_list = await asyncio.gather(
            self._store.get_facts(query.scope, fact_ids) if fact_ids else _no_facts(),
            self._store.get_turns(query.scope, turn_ids) if turn_ids else _no_turns(),
        )
        facts = {f.fact_id: f for f in facts_list}
        turns = {t.turn_id: t for t in turns_list}

        hits: list[RecallHit] = []
        for entry in fused:
            if entry.item_type is not ItemType.TURN:
                fact = facts.get(entry.item_id)
                if fact is None or not fact.current_at(query.as_of):
                    continue
                history = (
                    tuple(await self._store.history(query.scope, fact.fact_id))
                    if query.include_history
                    else ()
                )
                hits.append(self._fact_hit(entry, fact, history))
            else:
                turn = turns.get(entry.item_id)
                if turn is None or (
                    query.as_of is not None and turn.occurred_at > query.as_of
                ):
                    continue
                hits.append(self._turn_hit(entry, turn))
        return hits

    def _fact_hit(
        self, entry: Fused, fact: Fact, history: tuple[Fact, ...]
    ) -> RecallHit:
        tokens = self._count_tokens(fact.text) + sum(
            self._count_tokens(h.text) for h in history
        )
        return RecallHit(
            # A fact, or an observation: whichever channel found it.
            item_type=entry.item_type,
            item_id=fact.fact_id,
            text=fact.text,
            score=entry.score,
            ranks=MappingProxyType(dict(entry.ranks)),
            # Hindsight's effective instant: when it happened, else when it was
            # mentioned (`_coalesce_date`). An observation over undated facts
            # still says when its sources were last spoken.
            occurred_at=fact.valid_from or fact.mentioned_at,
            speaker=fact.speaker,
            status=fact.status,
            source_turn_ids=fact.source_turn_ids,
            source_fact_ids=fact.source_fact_ids,
            history=history,
            tokens=tokens,
        )

    def _turn_hit(self, entry: Fused, turn: Turn) -> RecallHit:
        return RecallHit(
            item_type=ItemType.TURN,
            item_id=turn.turn_id,
            text=turn.text,
            score=entry.score,
            ranks=MappingProxyType(dict(entry.ranks)),
            occurred_at=turn.occurred_at,
            speaker=turn.speaker,
            source_turn_ids=(turn.turn_id,),
            tokens=self._count_tokens(turn.text),
        )


async def _timed[T](channel: Channel, search: Awaitable[T]) -> T:
    """Log how long one channel took, as it finishes: a recall that is cut off by
    its caller's timeout still shows which channels were the slow ones."""
    started = time.perf_counter()
    try:
        return await search
    finally:
        logger.info(
            "weftmem channel %s: %.2fs", channel.value, time.perf_counter() - started
        )


def _turn_item(turn: Turn) -> IndexedItem:
    return IndexedItem(
        item_type=ItemType.TURN,
        item_id=turn.turn_id,
        scope=turn.scope,
        text=turn.text,
        occurred_at=turn.occurred_at,
    )


def _fact_item(fact: Fact) -> IndexedItem:
    return IndexedItem(
        item_type=fact.item_type,
        item_id=fact.fact_id,
        scope=fact.scope,
        text=fact.text,
        occurred_at=fact.valid_from,
        # The window an `as_of` read compares against; without it that read
        # could not tell a fact that held then from one that did not.
        valid_from=fact.valid_from,
        valid_to=fact.valid_to,
        # A superseded version stays indexed, marked, for as-of recall.
        current=fact.status in (FactStatus.ACTIVE, FactStatus.CONFLICTED),
    )


async def _no_facts() -> list[Fact]:
    return []


async def _no_turns() -> list[Turn]:
    return []


def _apply_combined_scoring(hits: list[RecallHit]) -> list[RecallHit]:
    """Hindsight's cross-encoder × secondary-signal formula.

    Upstream `search/reranking.py::apply_combined_scoring` normalizes the
    cross-encoder score and multiplies by recency, temporal-proximity, and
    proof-count boosts. Only reranked hits have a CE score; if any are missing,
    keep the cross-encoder order rather than substituting RRF scores.
    """
    if not hits or any(hit.rerank_normalized is None for hit in hits):
        return hits
    now = datetime.now(UTC)
    scored: list[tuple[float, int, RecallHit]] = []
    for position, hit in enumerate(hits):
        effective = hit.occurred_at
        days_ago = (
            max((now - effective).total_seconds() / 86400, 0.0) if effective else None
        )
        recency = max(0.1, 1.0 - days_ago / 365.0) if days_ago is not None else 0.5
        recency = min(recency, 0.5) if effective is None else recency
        temporal = 0.5
        rerank_normalized = hit.rerank_normalized
        if rerank_normalized is None:
            return hits
        proof_count = (
            len(hit.source_fact_ids) if hit.item_type is ItemType.OBSERVATION else 1
        )
        proof_norm = min(1.0, max(0.0, 0.5 + math.log(max(proof_count, 1)) / 10.0))
        recency_boost = 1.0 + 0.2 * (recency - 0.5)
        temporal_boost = 1.0 + 0.2 * (temporal - 0.5)
        proof_boost = 1.0 + 0.1 * (proof_norm - 0.5)
        combined = rerank_normalized * recency_boost * temporal_boost * proof_boost
        scored.append(
            (combined, position, hit.model_copy(update={"combined_score": combined}))
        )
    scored.sort(key=lambda row: (-row[0], row[1]))
    return [hit for _, _, hit in scored]


def _is_fact_like(hit: RecallHit) -> bool:
    """A fact or an observation: dense, self-contained statements, as opposed
    to the verbatim turns they were read from."""
    return hit.item_type is not ItemType.TURN


def _prefer_observations(hits: list[RecallHit]) -> list[RecallHit]:
    """Hindsight's `prefer_observations` (`memory_engine.py`, step 4.8): a raw
    fact that an observation in the result rests on is dropped, because the
    observation already says it and the room goes to the next-best result.
    A no-op without both kinds in the result."""
    covered = {
        fact_id
        for hit in hits
        if hit.item_type is ItemType.OBSERVATION
        for fact_id in hit.source_fact_ids
    }
    if not covered:
        return hits
    return [
        hit
        for hit in hits
        if not (hit.item_type is ItemType.FACT and hit.item_id in covered)
    ]


def _pack_by_kind(
    hits: Sequence[RecallHit], max_tokens: int, fact_share: float = FACT_BUDGET_SHARE
) -> tuple[list[RecallHit], int]:
    """Fill the note with turns and facts under one budget, capping the facts'
    share so a fact-rich index cannot starve the dialogue.

    Turns are packed first within everything the facts may not claim; facts then
    take what is left, which is more than the cap when turns are few. The result
    keeps the fused score order, because that order is what the model reads.
    """
    facts_deduped = _dedupe_facts(hits)
    facts = [hit for hit in facts_deduped if _is_fact_like(hit)]
    turns = [hit for hit in facts_deduped if not _is_fact_like(hit)]
    if not facts or not turns:
        kept, used = pack(facts_deduped, max_tokens, lambda hit: hit.tokens)
        return kept, used
    turn_floor = max(max_tokens - int(max_tokens * fact_share), 0)
    kept_turns, used_turns = pack(turns, turn_floor, lambda hit: hit.tokens)
    kept_facts, _ = pack(facts, max_tokens - used_turns, lambda hit: hit.tokens)
    keep_ids = {id(hit) for hit in (*kept_turns, *kept_facts)}
    kept = [hit for hit in facts_deduped if id(hit) in keep_ids]
    return kept, sum(hit.tokens for hit in kept)


def _dedupe_facts(hits: Sequence[RecallHit]) -> list[RecallHit]:
    """Drop facts that repeat one already kept.

    Extraction is per session, so the same statement often arrives from two
    sessions in slightly different words. Two facts sharing their first 80
    normalised characters are the same statement for retrieval purposes, and the
    second one only costs budget.
    """
    seen: set[str] = set()
    kept: list[RecallHit] = []
    for hit in hits:
        if not _is_fact_like(hit):
            kept.append(hit)
            continue
        key = " ".join(hit.text.lower().split())[:80]
        if key in seen:
            continue
        seen.add(key)
        kept.append(hit)
    return kept
