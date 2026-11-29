"""WeftMem engine: write turns, recall memory. Storage comes in through ports."""

from __future__ import annotations

import asyncio
import logging
from types import MappingProxyType
from typing import TYPE_CHECKING

from app.modules.weftmem.fusion import pack, rrf
from app.modules.weftmem.models import (
    CANDIDATES_PER_CHANNEL,
    Channel,
    Fact,
    ForgetReport,
    ItemType,
    RecallHit,
    RecallQuery,
    RecallResult,
    Turn,
    WriteAck,
)
from app.modules.weftmem.ports import IndexedItem, Reranker

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from app.modules.weftmem.fusion import Fused
    from app.modules.weftmem.models import Scope
    from app.modules.weftmem.ports import IndexHit, MemoryStore, SearchIndex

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

    async def write_turns(self, turns: Sequence[Turn]) -> WriteAck:
        """Store verbatim turns and make them searchable. One call writes for
        one scope: mixing owners in a batch is almost always a caller bug that
        would otherwise surface later as a leak."""
        if not turns:
            return WriteAck(turn_ids=())
        if any(t.scope != turns[0].scope for t in turns):
            raise ValueError("all turns in one write must share a scope")
        await self._store.put_turns(turns)
        items = [
            IndexedItem(
                item_type=ItemType.TURN,
                item_id=t.turn_id,
                scope=t.scope,
                text=t.text,
                occurred_at=t.occurred_at,
            )
            for t in turns
        ]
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
        items = [
            IndexedItem(
                item_type=ItemType.FACT,
                item_id=f.fact_id,
                scope=f.scope,
                text=f.text,
                occurred_at=f.valid_from,
            )
            for f in facts
        ]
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

    async def recall(self, query: RecallQuery) -> RecallResult:
        rankings = await self._search_channels(query)
        fused = rrf(rankings, boosts=query.channel_boosts)
        hits = await self._materialize(query, fused)
        hits = await self._maybe_rerank(query, hits)
        kept, used = _pack_by_kind(hits, query.max_tokens, self._fact_budget_share)
        if query.max_hits is not None and len(kept) > query.max_hits:
            # A count ceiling on top of the token budget: the budget answers
            # "how much window", this answers "how many items". Past a point
            # more hits only dilute attention, and a caller that will rerank
            # wants a short, deliberate list.
            kept = kept[: query.max_hits]
            used = sum(hit.tokens for hit in kept)
        return RecallResult(
            hits=tuple(kept),
            tokens_used=used,
            evidence_insufficient=not kept,
            candidates=MappingProxyType({c: len(r) for c, r in rankings.items()}),
        )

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

    async def _search_channels(        self, query: RecallQuery
    ) -> dict[Channel, list[IndexHit]]:
        limit = CANDIDATES_PER_CHANNEL[query.depth]
        channels = list(self._channels.items())
        results = await asyncio.gather(
            *(
                index.search(
                    query.scope,
                    query.query,
                    limit=limit,
                    item_types=query.item_types,
                    as_of=query.as_of,
                )
                for _, index in channels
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
        fact_ids = [f.item_id for f in fused if f.item_type is ItemType.FACT]
        turn_ids = [f.item_id for f in fused if f.item_type is ItemType.TURN]
        facts_list, turns_list = await asyncio.gather(
            self._store.get_facts(query.scope, fact_ids) if fact_ids else _no_facts(),
            self._store.get_turns(query.scope, turn_ids) if turn_ids else _no_turns(),
        )
        facts = {f.fact_id: f for f in facts_list}
        turns = {t.turn_id: t for t in turns_list}

        hits: list[RecallHit] = []
        for entry in fused:
            if entry.item_type is ItemType.FACT:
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
            item_type=ItemType.FACT,
            item_id=fact.fact_id,
            text=fact.text,
            score=entry.score,
            ranks=MappingProxyType(dict(entry.ranks)),
            occurred_at=fact.valid_from,
            speaker=fact.speaker,
            status=fact.status,
            source_turn_ids=fact.source_turn_ids,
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


async def _no_facts() -> list[Fact]:
    return []


async def _no_turns() -> list[Turn]:
    return []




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
    facts = [hit for hit in facts_deduped if hit.item_type is ItemType.FACT]
    turns = [hit for hit in facts_deduped if hit.item_type is not ItemType.FACT]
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
        if hit.item_type is not ItemType.FACT:
            kept.append(hit)
            continue
        key = " ".join(hit.text.lower().split())[:80]
        if key in seen:
            continue
        seen.add(key)
        kept.append(hit)
    return kept
