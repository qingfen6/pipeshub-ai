"""One embedding per question, however many channels ask for it."""

from __future__ import annotations

import asyncio

import pytest

from app.modules.weftmem.adapters.qdrant_index import CachingEmbedder


class _Slow:
    def __init__(self, *, fail_first: bool = False) -> None:
        super().__init__()
        self.queries: list[str] = []
        self.documents = 0
        self.release = asyncio.Event()
        self._fail_first = fail_first

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        self.documents += 1
        return [[1.0] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        self.queries.append(text)
        await self.release.wait()
        if self._fail_first and len(self.queries) == 1:
            raise RuntimeError("embedder down")
        return [float(len(text))]


async def test_three_channels_asking_at_once_cost_one_embedding() -> None:
    inner = _Slow()
    cache = CachingEmbedder(inner)
    calls = [asyncio.create_task(cache.aembed_query("我的猫叫什么")) for _ in range(3)]
    await asyncio.sleep(0)
    inner.release.set()
    assert await asyncio.gather(*calls) == [[6.0]] * 3
    assert inner.queries == ["我的猫叫什么"]


async def test_a_later_asker_finds_it_done() -> None:
    inner = _Slow()
    inner.release.set()
    cache = CachingEmbedder(inner)
    _ = await cache.aembed_query("q")
    _ = await cache.aembed_query("q")
    assert inner.queries == ["q"]


async def test_different_questions_are_embedded_separately() -> None:
    inner = _Slow()
    inner.release.set()
    cache = CachingEmbedder(inner)
    _ = await cache.aembed_query("a")
    _ = await cache.aembed_query("b")
    assert inner.queries == ["a", "b"]


async def test_a_caller_that_times_out_leaves_the_embedding_to_finish() -> None:
    inner = _Slow()
    cache = CachingEmbedder(inner)
    with pytest.raises(TimeoutError):
        _ = await asyncio.wait_for(cache.aembed_query("q"), 0.05)
    inner.release.set()
    await asyncio.sleep(0.01)
    # The retry finds the finished embedding instead of starting another.
    assert await cache.aembed_query("q") == [1.0]
    assert inner.queries == ["q"]


async def test_a_failure_is_not_cached() -> None:
    inner = _Slow(fail_first=True)
    inner.release.set()
    cache = CachingEmbedder(inner)
    with pytest.raises(RuntimeError, match="embedder down"):
        _ = await cache.aembed_query("q")
    await asyncio.sleep(0)
    assert await cache.aembed_query("q") == [1.0]
    assert inner.queries == ["q", "q"]


async def test_the_cache_is_bounded() -> None:
    inner = _Slow()
    inner.release.set()
    cache = CachingEmbedder(inner, max_entries=2)
    for text in ("a", "b", "c"):
        _ = await cache.aembed_query(text)
    _ = await cache.aembed_query("a")  # evicted, so embedded again
    assert inner.queries == ["a", "b", "c", "a"]


async def test_documents_are_not_cached() -> None:
    inner = _Slow()
    cache = CachingEmbedder(inner)
    _ = await cache.aembed_documents(["x"])
    _ = await cache.aembed_documents(["x"])
    assert inner.documents == 2
