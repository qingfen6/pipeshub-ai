"""In-memory lexical channel: BM25 over CJK-aware tokens.

Dependency-free on purpose. The tokenizer is the part that matters: whitespace
splitting makes every Chinese sentence one term, so no CJK query can match
anything. Character bigrams are the standard cheap substitute for a segmenter
and need no dictionary.
"""

from __future__ import annotations

import math
from typing import TYPE_CHECKING

from app.modules.weftmem.models import ItemType, scope_owns, scope_visible
from app.modules.weftmem.ports import IndexHit, OwnershipError

if TYPE_CHECKING:
    from collections.abc import Sequence
    from datetime import datetime

    from app.modules.weftmem.models import Scope
    from app.modules.weftmem.ports import IndexedItem

__all__ = ["InMemoryLexicalIndex", "tokenize"]

_K1 = 1.2
_B = 0.75

_Key = tuple[ItemType, str]


def _is_cjk(char: str) -> bool:
    code = ord(char)
    return (
        0x3040 <= code <= 0x30FF  # kana
        or 0x3400 <= code <= 0x4DBF  # CJK extension A
        or 0x4E00 <= code <= 0x9FFF  # CJK unified
        or 0xAC00 <= code <= 0xD7AF  # hangul
        or 0xF900 <= code <= 0xFAFF  # CJK compatibility
    )


def tokenize(text: str) -> list[str]:
    """Split into lowercase words plus CJK unigrams and bigrams.

    CJK characters count as word characters for `str.isalnum`, so a plain
    word regex would glue "iPhone手机" into one term; the run type is decided
    per character instead. Bigrams carry most of the signal; unigrams keep
    single-character terms ("钱", "猫") searchable.
    """
    tokens: list[str] = []
    word: list[str] = []
    cjk: list[str] = []

    def flush_word() -> None:
        if word:
            tokens.append("".join(word).lower())
            word.clear()

    def flush_cjk() -> None:
        if cjk:
            tokens.extend(cjk)
            tokens.extend(cjk[i] + cjk[i + 1] for i in range(len(cjk) - 1))
            cjk.clear()

    for char in text:
        if _is_cjk(char):
            flush_word()
            cjk.append(char)
        elif char.isalnum():
            flush_cjk()
            word.append(char)
        else:
            flush_word()
            flush_cjk()
    flush_word()
    flush_cjk()
    return tokens


class InMemoryLexicalIndex:
    """BM25 with collection statistics (N, df, average length) taken over the
    whole index rather than per tenant. That matches what a shared Qdrant
    collection with server-side IDF does, so rankings here predict
    production; it also means scores are only comparable within one query."""

    def __init__(self) -> None:
        super().__init__()
        self._items: dict[_Key, IndexedItem] = {}
        # Postings let a query touch only items sharing a token.
        self._postings: dict[str, dict[_Key, int]] = {}
        self._lengths: dict[_Key, int] = {}
        self._total_length = 0

    async def upsert(self, items: Sequence[IndexedItem]) -> None:
        for item in items:
            existing = self._items.get((item.item_type, item.item_id))
            if existing is not None and existing.scope != item.scope:
                raise OwnershipError(item.item_id)
        for item in items:
            key = (item.item_type, item.item_id)
            self._remove(key)
            tokens = tokenize(item.text)
            counts: dict[str, int] = {}
            for token in tokens:
                counts[token] = counts.get(token, 0) + 1
            self._items[key] = item
            self._lengths[key] = len(tokens)
            self._total_length += len(tokens)
            for token, count in counts.items():
                self._postings.setdefault(token, {})[key] = count

    async def delete(self, scope: Scope, item_ids: Sequence[str]) -> None:
        wanted = set(item_ids)
        doomed = [
            key
            for key, item in self._items.items()
            if key[1] in wanted and scope_owns(scope, item.scope)
        ]
        for key in doomed:
            self._remove(key)

    async def search(
        self,
        scope: Scope,
        query: str,
        *,
        limit: int,
        item_types: frozenset[ItemType],
        as_of: datetime | None = None,
    ) -> list[IndexHit]:
        terms = list(dict.fromkeys(tokenize(query)))
        if not terms or limit <= 0 or not self._items:
            return []
        total = len(self._items)
        average = self._total_length / total
        scores: dict[_Key, float] = {}
        eligible: dict[_Key, bool] = {}
        for term in terms:
            postings = self._postings.get(term)
            if not postings:
                continue
            df = len(postings)
            idf = math.log(1 + (total - df + 0.5) / (df + 0.5))
            for key, frequency in postings.items():
                allowed = eligible.get(key)
                if allowed is None:
                    allowed = eligible[key] = self._eligible(
                        self._items[key], scope, item_types, as_of
                    )
                if not allowed:
                    continue
                norm = _K1 * (1 - _B + _B * self._lengths[key] / average)
                gain = idf * frequency * (_K1 + 1) / (frequency + norm)
                scores[key] = scores.get(key, 0.0) + gain

        ranked = sorted(
            ((score, key) for key, score in scores.items() if score > 0),
            key=lambda pair: (-pair[0], pair[1][0].value, pair[1][1]),
        )[:limit]
        return [
            IndexHit(item_type=key[0], item_id=key[1], score=score)
            for score, key in ranked
        ]

    @staticmethod
    def _eligible(
        item: IndexedItem,
        scope: Scope,
        item_types: frozenset[ItemType],
        as_of: datetime | None,
    ) -> bool:
        if item.item_type not in item_types or not scope_visible(item.scope, scope):
            return False
        if as_of is None:
            return item.current
        if item.item_type is ItemType.TURN:
            return item.occurred_at is not None and item.occurred_at <= as_of
        starts = item.valid_from is None or item.valid_from <= as_of
        ends = item.valid_to is None or as_of < item.valid_to
        return starts and ends

    def _remove(self, key: _Key) -> None:
        item = self._items.pop(key, None)
        if item is None:
            return
        self._total_length -= self._lengths.pop(key, 0)
        for token in set(tokenize(item.text)):
            postings = self._postings.get(token)
            if postings is None:
                continue
            _ = postings.pop(key, None)
            if not postings:
                del self._postings[token]
