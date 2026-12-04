"""The temporal arm of recall: facts whose time falls in the window a query names.

Hindsight's recall runs four arms; this is the one that answers "what happened in
May 2023" and "what did he do last Friday". `retrieve_temporal_combined_sql`
(`engine/memories/pg/recall.py`) does it in SQL, in four steps, and each is kept:

1. read the window out of the query (`query_analyzer.py`, vendored; a query with
   no date in it has no temporal arm at all);
2. keep the facts whose time overlaps the window, ranked by similarity to the
   query, as a pool of `_TEMPORAL_POOL_SIZE`;
3. narrow the pool to `_TEMPORAL_ENTRY_POINTS` spread across the window in
   `_TEMPORAL_COVERAGE_BUCKETS` slices, so every slice of the window is heard
   before any slice is heard twice (`select_with_temporal_coverage`);
4. score each by how close it sits to the middle of the window.

Two things differ, both forced by the ports. Upstream filters by window before
the nearest-neighbour search; a `SearchIndex` has no window filter, so the pool
is taken from its best `scan` hits and filtered after. And upstream then
spreads along stored temporal and causal links; there is no link store yet, so
only the entry points are returned -- upstream does the same on a backend
without `unnest`, and says the other arms cover the rest.
"""

from __future__ import annotations

from dataclasses import dataclass
from datetime import UTC, datetime
from typing import TYPE_CHECKING

from app.modules.weftmem.models import Fact, ItemType
from app.modules.weftmem.ports import IndexedItem, IndexHit
from app.modules.weftmem.vendor.hindsight.search.temporal_extraction import (
    extract_temporal_constraint_async,
)
from app.modules.weftmem.vendor.hindsight.stored_dates import finite_utc

if TYPE_CHECKING:
    from collections.abc import Callable, Sequence

    from app.modules.weftmem.models import Scope
    from app.modules.weftmem.ports import MemoryStore, SearchIndex

__all__ = [
    "Candidate",
    "TemporalChannel",
    "best_date",
    "coalesce_date",
    "in_window",
    "select_with_temporal_coverage",
    "temporal_proximity",
]

# Upstream's tuning, `recall.py:305-307`.
_TEMPORAL_POOL_SIZE = 60  # candidates kept before coverage selection
_TEMPORAL_ENTRY_POINTS = 10  # entry points kept after coverage selection
_TEMPORAL_COVERAGE_BUCKETS = 8  # slices the window is divided into

#: How many of the similarity channel's best hits are considered. Upstream asks
#: the database for the best in-window ones; here the window is applied after.
DEFAULT_SCAN = 1_000


@dataclass(frozen=True, slots=True)
class Candidate:
    fact: Fact
    similarity: float


class TemporalChannel:
    """A `SearchIndex` that holds nothing of its own: it reads the store for
    time and a similarity channel for relevance."""

    def __init__(
        self,
        store: MemoryStore,
        similarity: SearchIndex,
        *,
        scan: int = DEFAULT_SCAN,
        reference_date: Callable[[], datetime | None] = lambda: None,
    ) -> None:
        super().__init__()
        self._store = store
        self._similarity = similarity
        self._scan = scan
        # What "last Friday" is counted from; None is upstream's own default,
        # the current moment in UTC.
        self._reference_date = reference_date

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        # Derived from the store on every search: there is nothing to keep.
        del items

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        del scope, item_ids

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        if limit <= 0 or ItemType.FACT not in item_types or not query.strip():
            return []
        window = await extract_temporal_constraint_async(
            query, reference_date=self._reference_date()
        )
        if window is None:
            return []
        start, end = _aware(window[0]), _aware(window[1])

        hits = await self._similarity.search(
            scope,
            query,
            limit=self._scan,
            item_types=frozenset({ItemType.FACT}),
            as_of=as_of,
        )
        facts = {
            fact.fact_id: fact
            for fact in await self._store.get_facts(
                scope, [hit.item_id for hit in hits]
            )
        }
        pool = [
            Candidate(fact, hit.score)
            for hit in hits
            if (fact := facts.get(hit.item_id)) is not None
            and fact.current_at(as_of)
            and in_window(fact, start, end)
        ][:_TEMPORAL_POOL_SIZE]
        entries = select_with_temporal_coverage(
            pool, start, end, _TEMPORAL_ENTRY_POINTS, _TEMPORAL_COVERAGE_BUCKETS
        )
        return [
            IndexHit(
                item_type=ItemType.FACT,
                item_id=entry.fact.fact_id,
                score=temporal_proximity(entry.fact, start, end),
            )
            for entry in entries
        ][:limit]


def _aware(value: datetime) -> datetime:
    # Upstream stamps a naive window as UTC (`retrieve_temporal_combined_sql`).
    return value if value.tzinfo is not None else value.replace(tzinfo=UTC)


def in_window(fact: Fact, start: datetime, end: datetime) -> bool:
    """Upstream's overlap rule, `recall.py:487-496`: the fact's occurred range
    overlaps the window, or it was mentioned in the window, or either end of its
    range lies in it."""
    occurred_start, occurred_end = (
        finite_utc(fact.valid_from),
        finite_utc(fact.valid_to),
    )
    mentioned = finite_utc(fact.mentioned_at)
    return (
        (
            occurred_start is not None
            and occurred_end is not None
            and occurred_start <= end
            and occurred_end >= start
        )
        or (mentioned is not None and start <= mentioned <= end)
        or (occurred_start is not None and start <= occurred_start <= end)
        or (occurred_end is not None and start <= occurred_end <= end)
    )


def coalesce_date(fact: Fact) -> datetime | None:
    """`recall.py:316`: the fact's effective time -- COALESCE(occurred_start,
    mentioned_at, occurred_end)."""
    return (
        finite_utc(fact.valid_from)
        or finite_utc(fact.mentioned_at)
        or finite_utc(fact.valid_to)
    )


def best_date(fact: Fact) -> datetime | None:
    """`recall.py:321`: the single time a fact is scored at -- the midpoint of
    its occurred range when both ends are known, else whichever end is, else
    when it was mentioned."""
    start, end = finite_utc(fact.valid_from), finite_utc(fact.valid_to)
    if start is not None and end is not None:
        return start + (end - start) / 2
    return start or end or finite_utc(fact.mentioned_at)


def temporal_proximity(fact: Fact, start: datetime, end: datetime) -> float:
    """`recall.py:558-564`: 1 at the middle of the window, 0 at its edges, and
    neutral (0.5) for a fact with no date to place."""
    total_days = (end - start).total_seconds() / 86400
    best = best_date(fact)
    if best is None:
        return 0.5
    if total_days <= 0:
        return 1.0
    mid = start + (end - start) / 2
    days_from_mid = abs((best - mid).total_seconds() / 86400)
    return 1.0 - min(days_from_mid / (total_days / 2), 1.0)


def select_with_temporal_coverage(
    pool: Sequence[Candidate],
    start: datetime,
    end: datetime,
    limit: int,
    n_buckets: int,
) -> list[Candidate]:
    """`recall.py:330`: pick `limit` entry points from a similarity-ranked pool,
    spread across the window.

    The window is split into `n_buckets` equal slices. Candidates are taken
    round-robin across the slices that contain them -- the best-similarity item
    from each populated slice first, then the second-best from each, and so on --
    so every populated slice is represented before any slice contributes a
    second item. When the dates are degenerate (all in one slice) this collapses
    to plain similarity order.
    """
    if len(pool) <= limit:
        return list(pool)

    ranked = sorted(pool, key=lambda c: c.similarity, reverse=True)
    span = (end - start).total_seconds()

    def bucket(candidate: Candidate) -> int:
        moment = coalesce_date(candidate.fact)
        if moment is None or span <= 0:
            return 0
        fraction = (moment - start).total_seconds() / span
        return max(0, min(int(fraction * n_buckets), n_buckets - 1))

    buckets: dict[int, list[Candidate]] = {}
    for candidate in ranked:  # similarity-desc, so each slice inherits that order
        buckets.setdefault(bucket(candidate), []).append(candidate)

    selected: list[Candidate] = []
    tier = 0
    while len(selected) < limit and any(len(b) > tier for b in buckets.values()):
        # The tier-th best item of every slice that still has one, strongest first.
        tier_rows = [b[tier] for b in buckets.values() if len(b) > tier]
        tier_rows.sort(key=lambda c: c.similarity, reverse=True)
        for candidate in tier_rows:
            if len(selected) < limit:
                selected.append(candidate)
        tier += 1
    return selected
