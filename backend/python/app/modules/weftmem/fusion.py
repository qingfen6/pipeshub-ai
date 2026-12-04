"""Ranking steps of recall: fuse channel rankings, then pack to a budget.

Fusion is Hindsight's (`search/fusion.py`, vendored verbatim): reciprocal-rank
fusion over the retrieval arms, with the recall boost's pre-cap trim
(`search/recall_boost.py`). This module only translates between our channels
and upstream's arms and back; it adds no ranking of its own. Kept free of I/O so
ablations (drop a channel, change k) are unit tests.

Upstream names its arms by position: semantic, bm25, graph, temporal. Our
channels map onto them as dense, lexical, structural, temporal; the one channel
with no upstream arm (summary) takes the next position, as upstream's own
``source_N`` naming does.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.modules.weftmem.models import Channel, ItemType
from app.modules.weftmem.vendor.hindsight.search.fusion import (
    interleave_fusion,
    reciprocal_rank_fusion,
)
from app.modules.weftmem.vendor.hindsight.search.recall_boost import (
    BOOST_LEVELS,
    trim_merged_candidates,
)
from app.modules.weftmem.vendor.hindsight.search.types import (
    MergedCandidate,
    RetrievalResult,
)

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from app.modules.weftmem.ports import IndexHit

__all__ = [
    "RERANKER_MAX_CANDIDATES",
    "RRF_K",
    "Fused",
    "interleave",
    "pack",
    "rrf",
]

# Upstream's default (`fusion.py: reciprocal_rank_fusion(k=60)`).
RRF_K = 60

#: Upstream's `DEFAULT_RERANKER_MAX_CANDIDATES` (`config.py:1561`): how many fused
#: candidates go on to the next stage. Only a pool larger than this is cut, and
#: that cut is where a recall boost acts.
RERANKER_MAX_CANDIDATES = 300

#: Our channels in upstream's arm order, which is the order its fusion names
#: them in (``source_names`` in `reciprocal_rank_fusion`).
_ARM_ORDER = (
    Channel.DENSE,
    Channel.LEXICAL,
    Channel.STRUCTURAL,
    Channel.TEMPORAL,
    Channel.SUMMARY,
)
_ARM_NAMES = ("semantic", "bm25", "graph", "temporal", "source_4")


@dataclass(slots=True)
class Fused:
    item_type: ItemType
    item_id: str
    score: float
    ranks: dict[Channel, int] = field(default_factory=dict[Channel, int])


def rrf(
    rankings: Mapping[Channel, Sequence[IndexHit]],
    *,
    k: int = RRF_K,
    boosts: Mapping[Channel, str] | None = None,
    max_candidates: int = RERANKER_MAX_CANDIDATES,
) -> list[Fused]:
    """Reciprocal-rank fusion, best first.

    A channel that returns an item twice votes for it once (its better rank),
    where upstream would count both: upstream's arms never repeat an id, ours
    may, and a channel must not be able to vote for one item more than once.

    `boosts` maps a channel to a recall-boost level (``low``/``medium``/
    ``high``, upstream's `BOOST_LEVELS`). As upstream does it, a boost acts only
    when the pool is larger than `max_candidates`: the pool is then ordered with
    the boosted arms promoted in rank space and cut, so a boosted arm's hits
    survive the cut instead of being trimmed by raw RRF score. A pool within
    the cap is returned in plain fusion order. Ties keep upstream's order: the
    first arm to see an item places it first.
    """
    levels = _levels(boosts)
    merged = _fuse(rankings, lambda lists: reciprocal_rank_fusion(lists, k=k))
    trimmed = trim_merged_candidates(merged.candidates, max_candidates, levels).kept
    return [_fused(c, merged.keys) for c in trimmed]


def interleave(rankings: Mapping[Channel, Sequence[IndexHit]]) -> list[Fused]:
    """Round-robin fusion: every arm's best hit gets a slot before any arm's
    second. Upstream's choice when the point is to find a near-identical twin
    (consolidation looking for the observation to update) rather than to rank
    by agreement between arms; see `interleave_fusion`'s docstring."""
    merged = _fuse(rankings, interleave_fusion)
    return [_fused(c, merged.keys) for c in merged.candidates]


@dataclass(slots=True)
class _Merged:
    candidates: list[MergedCandidate]
    # Upstream's id back to our (type, id): a turn id and a fact id may be the
    # same string, so the id handed to upstream carries the type.
    keys: dict[str, tuple[ItemType, str]]


def _fuse(
    rankings: Mapping[Channel, Sequence[IndexHit]],
    fuse_lists: Callable[[list[list[RetrievalResult]]], list[MergedCandidate]],
) -> _Merged:
    keys: dict[str, tuple[ItemType, str]] = {}
    lists: list[list[RetrievalResult]] = []
    for channel in _ARM_ORDER:
        arm: list[RetrievalResult] = []
        seen: set[str] = set()
        for hit in rankings.get(channel, ()):
            key = f"{hit.item_type.value}:{hit.item_id}"
            if key in seen:
                continue
            seen.add(key)
            keys[key] = (hit.item_type, hit.item_id)
            arm.append(RetrievalResult(id=key, text="", fact_type=hit.item_type.value))
        lists.append(arm)
    # Trailing empty arms change nothing but the number of lists upstream sees.
    while lists and not lists[-1]:
        _ = lists.pop()
    return _Merged(fuse_lists(lists), keys)


def _fused(
    candidate: MergedCandidate, keys: Mapping[str, tuple[ItemType, str]]
) -> Fused:
    item_type, item_id = keys[candidate.id]
    ranks = {
        channel: candidate.source_ranks[f"{name}_rank"]
        for channel, name in zip(_ARM_ORDER, _ARM_NAMES, strict=True)
        if f"{name}_rank" in candidate.source_ranks
    }
    return Fused(item_type, item_id, candidate.rrf_score, ranks)


def _levels(boosts: Mapping[Channel, str] | None) -> dict[str, str]:
    """Channel -> level, as upstream's arm name -> level."""
    levels: dict[str, str] = {}
    for channel, level in (boosts or {}).items():
        if level not in BOOST_LEVELS:
            raise ValueError(
                f"boost for {channel.value} must be one of {sorted(BOOST_LEVELS)}, "
                f"not {level!r}"
            )
        levels[_ARM_NAMES[_ARM_ORDER.index(channel)]] = level
    return levels


def pack[T](
    items: Sequence[T], max_tokens: int, cost: Callable[[T], int]
) -> tuple[list[T], int]:
    """Greedy, order-preserving fill. An item too large for the space left is
    skipped rather than ending the fill, so one long turn cannot crowd out the
    short facts ranked after it. Returns (kept, tokens used)."""
    kept: list[T] = []
    used = 0
    for item in items:
        tokens = cost(item)
        if used + tokens <= max_tokens:
            kept.append(item)
            used += tokens
    return kept, used
