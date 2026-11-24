"""Pure ranking steps of recall: fuse channel rankings, then pack to a budget.

Kept free of I/O so ablations (drop a channel, change k) are unit tests.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import TYPE_CHECKING

from app.modules.weftmem.models import Channel, ItemType

if TYPE_CHECKING:
    from collections.abc import Callable, Mapping, Sequence

    from app.modules.weftmem.ports import IndexHit

__all__ = ["RRF_K", "Fused", "pack", "rrf"]

# The constant from the original RRF paper's experiments; small changes move
# little, and our own evals decide whether to tune it.
RRF_K = 60


@dataclass(slots=True)
class Fused:
    item_type: ItemType
    item_id: str
    score: float
    ranks: dict[Channel, int] = field(default_factory=dict[Channel, int])


def rrf(
    rankings: Mapping[Channel, Sequence[IndexHit]], *, k: int = RRF_K
) -> list[Fused]:
    """Reciprocal-rank fusion. An item a channel returns twice keeps its best
    rank there, so a channel cannot vote for one item more than once. Ties
    break on (type, id) so the order is deterministic across runs."""
    fused: dict[tuple[ItemType, str], Fused] = {}
    for channel, hits in rankings.items():
        seen: set[tuple[ItemType, str]] = set()
        for rank, hit in enumerate(hits, start=1):
            key = (hit.item_type, hit.item_id)
            if key in seen:
                continue
            seen.add(key)
            entry = fused.get(key)
            if entry is None:
                entry = fused[key] = Fused(hit.item_type, hit.item_id, 0.0)
            entry.score += 1.0 / (k + rank)
            entry.ranks[channel] = rank
    return sorted(
        fused.values(), key=lambda f: (-f.score, f.item_type.value, f.item_id)
    )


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
