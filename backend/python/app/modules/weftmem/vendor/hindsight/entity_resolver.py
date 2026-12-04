"""SUBSET of Hindsight's entity resolver (MIT): the in-memory naming rules only.

Upstream ``engine/memories/pg/entity_resolver.py`` (1,494 lines at commit c828c7e)
is the Postgres entity registry: candidate lookup through pg_trgm SQL, the
co-occurrence statistics table and the post-transaction stat flush. None of that
is copied. What is copied, cut by line range (61-151 and 203-354) and otherwise
untouched, is the part that decides whether two names are the same entity from
the names alone: the word-by-word agreement check (``_tokens_are_compatible``,
with its number rule), the prefix-filtering trigram join over a batch of new
names (``_find_intrabatch_similar_pairs``) and the clustering that picks one
spelling per cluster (``_cluster_new_entity_names``).

Its one import change: ``from ...trigram import ...`` is ``from .trigram import
...``, the vendored copy of the same module.
"""

import math
import re
from dataclasses import dataclass
from difflib import SequenceMatcher
from functools import lru_cache
from typing import Final

from .trigram import TRGM_WORD, trigram_set

__all__ = [
    "_cluster_new_entity_names",
    "_find_intrabatch_similar_pairs",
    "_tokens_are_compatible",
]


@dataclass
class _SimilarNamePair:
    """A pair of in-batch new-entity names judged similar enough to be the same entity."""

    name_a: str
    name_b: str


# The in-batch dedup pass is O(N^2) over the batch's *new* names. It is sub-millisecond for a
# normal retain (a handful of new entities) but scales quadratically — measured on the retain hot
# path: ~0.8ms at 100 names, ~5ms at 250, ~22ms at 500, ~81ms at 1000. So skip it past this many
# unique new names and log rather than silently degrade; the cap sits well above any realistic
# single-retain new-entity count while bounding the tail.
_INTRABATCH_MAX_NAMES = 250

# Trigram similarity at which two names are the same words in some order, differing only in case,
# punctuation or decoration — pg_trgm builds its trigrams per word, so identical sets means the
# separators are all that differ. Name evidence that strong stands on its own.
_IDENTICAL_TRIGRAMS: Final[float] = 1.0

# Sequence ratio at/above which two *words* count as the same word. Calibrated on the pair this
# exists to reject — "John Smith" vs "Jane Smith", where john/jane is 0.50 — against the legitimate
# word-level differences below it: são/sao 0.67, waler/wall 0.67, arbor/arbour 0.91. Abbreviations
# (corp/corporation, 0.53) are admitted by the prefix rule instead, not by lowering this.
_MIN_TOKEN_SIMILARITY: Final[float] = 0.6


@lru_cache(maxsize=100_000)
def _tokens_match(a: str, b: str) -> bool:
    """Whether two words are plausibly the same word — equal, an abbreviation of, or a near-miss.

    Memoized because the in-batch caller is quadratic in names and its pairs overwhelmingly repeat
    the same words: 250 names of the shape "Acme Corporation Subsidiary 0001" produce 31k similar
    pairs whose word comparisons are 90% duplicates, and caching them takes that filtering pass from
    ~1.0s to ~0.27s of un-yielded CPU. Pure function of two short strings, so the cache is only a
    speed-up; the bound is there to keep a pathological bank from growing it without limit.
    """
    return a == b or a.startswith(b) or b.startswith(a) or SequenceMatcher(None, a, b).ratio() >= _MIN_TOKEN_SIMILARITY


_DIGIT_RUN = re.compile(r"\d+(?:\.\d+)*")


@lru_cache(maxsize=100_000)
def _numbers_in(name: str) -> frozenset[str]:
    """Find the numbers in a name ("UA0123" gives {"123"}, "4.0" gives {"4"}).

    Memoized for the same reason as ``_tokens_match``: the in-batch caller compares each name
    with many others.
    """
    numbers = []
    for run in _DIGIT_RUN.findall(name):
        parts = run.split(".")
        parts[0] = parts[0].lstrip("0") or "0"
        # Drop an all-zero part, but keep 3.10 distinct from 3.1.
        if len(parts) == 2 and not parts[1].strip("0"):
            parts.pop()
        numbers.append(".".join(parts))
    return frozenset(numbers)


def _tokens_are_compatible(a: str, b: str) -> bool:
    """Whether two multi-word names agree word by word.

    Whole-name similarity lets one long shared word drown out a completely different short one:
    "John Smith" and "Jane Smith" are 0.47 by trigram and 0.80 by sequence ratio, so two people who
    share a surname and a workplace scored as one entity. Every word of the shorter name has to find
    a counterpart in the longer one — the same floor the whole name already faces, applied where the
    evidence actually is.

    Single-word names are exempt, and deliberately: with one token the whole-name check *is* the
    token check, and imposing this on top would reject real variants that have no long shared word
    to hide behind ("Nick"/"Nicolas" is 0.55).

    Numbers get a stricter rule. A number names one specific thing, so "Room 101" and "Room 102"
    are two rooms and not a typo, yet 101/102 is 0.67 by sequence ratio and passes the word cutoff.
    When each name has a number the other lacks, they are two things, and single-word names are not
    exempt from this ("UA123"/"UA124"). A first version required the numbers to match exactly, which
    also split a name from its more specific form ("Q3 earnings"/"Q3 2024 earnings", "Boeing 737
    MAX"/"Boeing 737 MAX 8"); when one name's numbers are a subset of the other's, the word check
    decides as before, as it does when only one name has a number ("Python"/"Python 3").
    """
    numbers_a, numbers_b = _numbers_in(a), _numbers_in(b)
    if numbers_a - numbers_b and numbers_b - numbers_a:
        return False
    ta, tb = TRGM_WORD.findall(a.lower()), TRGM_WORD.findall(b.lower())
    if len(ta) < 2 and len(tb) < 2:
        return True
    short, rest = (ta, tb) if len(ta) <= len(tb) else (tb, ta)
    return all(any(_tokens_match(word, other) for other in rest) for word in short)



@dataclass(frozen=True, slots=True)
class _PrefixIndexed:
    """One name's trigram set, prepared for the prefix-filtering join.

    ``prefix`` is the leading slice of the trigrams sorted rarest-first — the only tokens the
    join indexes or probes on. ``input_index`` is the name's position in the caller's list, kept
    so emitted pairs read in input order however the join happened to reach them.
    """

    size: int
    prefix: list[str]
    trigrams: set[str]
    name: str
    input_index: int


def _find_intrabatch_similar_pairs(names: list[str], threshold: float) -> list[_SimilarNamePair]:
    """Every pair of ``names`` whose in-memory trigram similarity meets ``threshold``.

    Exactly the pairs the old O(N^2) double loop found — same Jaccard, same cutoff — reached by a
    prefix-filtering set-similarity join rather than by comparing every pair. Sort each name's
    trigrams rarest-first and index only the leading ``|A| - ceil(threshold * |A|) + 1`` of them:
    two sets sharing none of those tokens cannot overlap enough to clear ``threshold``, so only
    the pairs that survive the probe are verified. Each name's prefix is cut from its own size,
    which is what makes the pruning lossless: a qualifying pair needs an overlap of at least
    ``ceil(threshold * max(|A|, |B|))``, and the shorter set's prefix — cut for its own smaller
    size — is longer than that bound demands, so the pair cannot slip past both prefixes.

    On a batch of distinct names at the default 0.5 cutoff that verifies ~5% of the pairs: 3.9x
    faster than the double loop at the ``_INTRABATCH_MAX_NAMES`` cap of 250, 8x at 1000 — see
    ``benchmarks/micro/entity_resolver_bench.py``. Measured against the shape retain actually
    produces (9,525 per-document name batches harvested from the LoCoMo and LongMemEval corpora,
    median 58 distinct names, p95 156): 2.5x over the whole corpus, but the win is all in the
    tail. Under ~50 names the index costs more than it saves — 0.55x at the smallest sizes,
    which is 40 microseconds on a batch that takes 0.05ms either way — and half of real batches
    are that small. A size threshold would buy back tens of microseconds on the median batch at
    the price of a second code path, so there isn't one.

    The pruning buys nothing when the names really are all alike — 250 names of the shape
    "Acme Corporation Subsidiary 0001" probe into every bucket and pay the index on top of the
    full quadratic verification, ~1.2x slower than the double loop. That worst case is ~29ms at
    the cap, which is why there is one code path here instead of a size or shape heuristic — but
    it is also why the cap should not be raised on the strength of the distinct-name numbers
    alone: the same shape at 500 names costs ~156ms of un-yielded CPU.

    ``threshold`` is validated to ``0 < t <= 1`` (``entity_intrabatch_merge_similarity``), so a
    name with no trigrams at all — no word characters, e.g. "!!!" — can never reach it and is
    left out of the join entirely.
    """
    if len(names) < 2:
        return []

    trigrams = [trigram_set(n) for n in names]

    # How common each trigram is in this batch. Sorting each set by it puts the tokens that
    # discriminate best up front, which is what keeps the indexed prefixes small.
    freq: dict[str, int] = {}
    for t in trigrams:
        for tri in t:
            freq[tri] = freq.get(tri, 0) + 1

    indexed: list[_PrefixIndexed] = []
    for input_index, (t, name) in enumerate(zip(trigrams, names)):
        if not t:
            continue
        ordered = sorted(t, key=lambda tri: (freq[tri], tri))
        prefix_len = len(ordered) - math.ceil(threshold * len(ordered)) + 1
        indexed.append(
            _PrefixIndexed(
                size=len(ordered),
                prefix=ordered[:prefix_len],
                trigrams=t,
                name=name,
                input_index=input_index,
            )
        )

    # Shortest set first — not for correctness (the prefixes are lossless in any order) but so
    # that a probe only ever meets sets no larger than itself, which is what gives the size
    # filter below something to reject. Ties break on input order, keeping the walk deterministic.
    indexed.sort(key=lambda e: (e.size, e.input_index))

    postings: dict[str, list[int]] = {}
    pairs: list[_SimilarNamePair] = []
    for position, entry in enumerate(indexed):
        candidates: set[int] = set()
        for tri in entry.prefix:
            candidates.update(postings.get(tri, ()))

        # |b| >= threshold * |a| is implied by the Jaccard cutoff (the intersection can never
        # exceed the smaller set), and rejects a candidate without touching its trigrams.
        min_size = threshold * entry.size
        for other_position in candidates:
            other = indexed[other_position]
            if other.size < min_size:
                continue
            intersection = len(entry.trigrams & other.trigrams)
            union = entry.size + other.size - intersection
            if union and (intersection / union) >= threshold:
                first, second = (entry, other) if entry.input_index < other.input_index else (other, entry)
                pairs.append(_SimilarNamePair(name_a=first.name, name_b=second.name))

        for tri in entry.prefix:
            postings.setdefault(tri, []).append(position)

    return pairs


def _cluster_new_entity_names(
    rep_by_lower: dict[str, str],
    count_by_lower: dict[str, int],
    pairs: list[_SimilarNamePair],
) -> dict[str, str]:
    """Union-find the similar-name pairs into clusters and pick one canonical name each.

    Args:
        rep_by_lower: lowercase name -> a representative original-case spelling of it.
        count_by_lower: lowercase name -> how many mentions carry it (for canonical choice).
        pairs: name pairs judged similar (order/case irrelevant; compared lowercased).

    Returns:
        lowercase name -> canonical original-case name for its cluster. Singletons map to
        themselves, so the caller can look up every member uniformly.
    """
    parent: dict[str, str] = {nl: nl for nl in rep_by_lower}

    def find(x: str) -> str:
        while parent[x] != x:
            parent[x] = parent[parent[x]]  # path halving
            x = parent[x]
        return x

    for pair in pairs:
        a, b = pair.name_a.lower(), pair.name_b.lower()
        if a in parent and b in parent:
            ra, rb = find(a), find(b)
            if ra != rb:
                parent[ra] = rb

    clusters: dict[str, list[str]] = {}
    for nl in rep_by_lower:
        clusters.setdefault(find(nl), []).append(nl)

    canonical_by_member: dict[str, str] = {}
    for members in clusters.values():
        # Canonical = most-mentioned, then shortest, then lexicographically smallest — a
        # deterministic pick that prefers the plainest spelling in the cluster.
        canonical_lower = min(members, key=lambda nl: (-count_by_lower[nl], len(rep_by_lower[nl]), rep_by_lower[nl]))
        canonical_name = rep_by_lower[canonical_lower]
        for nl in members:
            canonical_by_member[nl] = canonical_name
    return canonical_by_member
