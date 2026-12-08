"""Entity names, resolved the way Hindsight's retain resolves them within a batch.

Extraction hands back whatever spelling the model wrote: "Nate", "nate",
"Joanna\\nSmith", "turtle" and "turtles". Hindsight's retain does two things
before a name becomes an entity, and this does the same two:

1. **Intake** (`store_entity_names`, `retain/entity_processing.py`): whitespace
   collapsed, blank and oversized names dropped, case-insensitive duplicates
   collapsed.
2. **In-batch merge** (`_intrabatch_canonical_map`, `memories/pg/entity_resolver.py`):
   names of one retain that are the same entity under a typo or a plural are
   clustered, by trigram similarity gated by a word-by-word agreement check, and
   each cluster takes its most-mentioned (then shortest) spelling. The word check
   is what keeps "Dr John Richardson" and "Dr Jane Richardson" apart.

After the in-batch pass, the async resolver below consults a small user-scoped
canonical-name registry through `MemoryStore`. This uses exact normalized alias
keys rather than upstream's pg_trgm/co-occurrence registry; those SQL scores
remain unported.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.modules.weftmem.models import entity_key
from app.modules.weftmem.vendor.hindsight.entity_resolver import (
    _cluster_new_entity_names,
    _find_intrabatch_similar_pairs,
    _tokens_are_compatible,
)
from app.modules.weftmem.vendor.hindsight.retain.entity_processing import (
    store_entity_names,  # pyright: ignore[reportUnknownVariableType]
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.models import Scope
    from app.modules.weftmem.ports import MemoryStore

__all__ = ["INTRABATCH_MERGE_SIMILARITY", "INTRABATCH_MAX_NAMES", "resolve_entities"]

logger = logging.getLogger(__name__)

#: Upstream's `DEFAULT_ENTITY_INTRABATCH_MERGE_SIMILARITY` (`config.py:2346`).
INTRABATCH_MERGE_SIMILARITY = 0.5

#: Upstream's `_INTRABATCH_MAX_NAMES`: the in-batch pass is quadratic, so past
#: this many distinct new names it is skipped, not slowed.
INTRABATCH_MAX_NAMES = 250


def resolve_entities(
    entities_per_fact: Sequence[Sequence[str]],
) -> list[tuple[str, ...]]:
    """The entities of each fact after intake and the in-batch merge, aligned to
    the input by index. A name keeps its first position in its fact."""
    taken = [
        store_entity_names([{"text": name} for name in names])
        for names in entities_per_fact
    ]
    canonical = _canonical_by_lower([name for names in taken for name in names])
    resolved: list[tuple[str, ...]] = []
    for names in taken:
        seen: set[str] = set()
        merged: list[str] = []
        for name in names:
            chosen = canonical.get(name.lower(), name)
            if chosen.lower() not in seen:
                seen.add(chosen.lower())
                merged.append(chosen)
        resolved.append(tuple(merged))
    return resolved


async def resolve_entities_across_batches(
    store: MemoryStore,
    scope: Scope,
    entities_per_fact: Sequence[Sequence[str]],
) -> list[tuple[str, ...]]:
    """Apply Hindsight's in-batch merge, then reuse the scoped registry's
    canonical spelling across batches. New aliases are registered with
    ensure-only semantics so a concurrent earlier batch keeps its spelling.
    """
    cleaned = [
        store_entity_names([{"text": name} for name in names])
        for names in entities_per_fact
    ]
    in_batch_map = _canonical_by_lower([name for names in cleaned for name in names])
    in_batch = resolve_entities(cleaned)
    aliases = list(dict.fromkeys(name for names in cleaned for name in names))
    batch_names = [in_batch_map.get(name.lower(), name) for name in aliases]
    existing = await store.resolve_entity_names(scope, [*aliases, *batch_names])
    remembered: dict[str, str] = {}
    for raw, batch_name in zip(aliases, batch_names, strict=True):
        canonical = existing.get(
            entity_key(raw), existing.get(entity_key(batch_name), batch_name)
        )
        remembered.setdefault(raw, canonical)
        remembered.setdefault(batch_name, canonical)
        remembered.setdefault(canonical, canonical)
    if remembered:
        await store.remember_entity_names(scope, remembered)
    # Read once more after ensure-only writes: if concurrent batches first
    # encountered one alias, their stored spelling wins consistently.
    persisted = await store.resolve_entity_names(scope, [*aliases, *batch_names])
    result: list[tuple[str, ...]] = []
    for raw_names, resolved_names in zip(cleaned, in_batch, strict=True):
        final: list[str] = []
        seen: set[str] = set()
        for raw, batch_name in zip(raw_names, resolved_names, strict=True):
            canonical = persisted.get(
                entity_key(raw), persisted.get(entity_key(batch_name), batch_name)
            )
            key = entity_key(canonical)
            if key and key not in seen:
                seen.add(key)
                final.append(canonical)
        result.append(tuple(final))
    return result


def _canonical_by_lower(mentions: Sequence[str]) -> dict[str, str]:
    """`_intrabatch_canonical_map`: each new name (lowercased) to its cluster's
    canonical spelling; empty when there is nothing to merge."""
    rep_by_lower: dict[str, str] = {}
    count_by_lower: dict[str, int] = {}
    for name in mentions:
        lower = name.lower()
        _ = rep_by_lower.setdefault(lower, name)
        count_by_lower[lower] = count_by_lower.get(lower, 0) + 1

    if len(rep_by_lower) < 2:
        return {}  # nothing to compare
    if len(rep_by_lower) > INTRABATCH_MAX_NAMES:
        logger.warning(
            "Skipping in-batch entity dedup: %d unique new names exceeds the %d cap "
            "(O(N^2) trigram comparison); same-batch surface variants may not be merged.",
            len(rep_by_lower),
            INTRABATCH_MAX_NAMES,
        )
        return {}
    pairs = [
        pair
        for pair in _find_intrabatch_similar_pairs(
            list(rep_by_lower.values()), INTRABATCH_MERGE_SIMILARITY
        )
        # Trigram similarity alone lets a long shared word drown out a different
        # short one; the pair must also agree word by word.
        if _tokens_are_compatible(pair.name_a, pair.name_b)
    ]
    if not pairs:
        return {}
    return _cluster_new_entity_names(rep_by_lower, count_by_lower, pairs)
