"""Reranker wiring and the turn share: offline tests with fakes.

The real encoder and cross-encoder are not loaded here — a test that downloads
or warms a model is a test that fails on a cold machine. What is asserted is the
wiring: that a reranker can reorder and truncate, that its failure falls back to
fused order, and that facts cannot take the whole note.
"""

from __future__ import annotations

import asyncio
from datetime import UTC, datetime

from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    ItemType,
    RecallHit,
    RecallQuery,
    Role,
    Scope,
    Turn,
)

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 11, 29, 12, 0, tzinfo=UTC)


class _Reverse:
    """Puts the worst-scoring hit first, so the effect is unmistakable."""

    def __init__(self, *, explode: bool = False) -> None:
        self.calls: list[int] = []
        self._explode = explode

    async def rerank(
        self, query: str, hits: list[RecallHit], *, top_n: int
    ) -> list[RecallHit]:
        self.calls.append(len(hits))
        if self._explode:
            raise RuntimeError("model unavailable")
        return list(reversed(hits))[:top_n]


def _engine(reranker: object | None = None) -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(),
        {Channel.LEXICAL: InMemoryLexicalIndex()},
        reranker=reranker,  # type: ignore[arg-type]
    )


def _turn(index: int, text: str) -> Turn:
    return Turn(
        turn_id=f"t{index}",
        scope=SCOPE,
        conversation_id="c1",
        role=Role.USER,
        speaker="Joanna",
        text=text,
        occurred_at=NOW,
    )


def test_reranker_reorders_and_truncates() -> None:
    async def scenario(reranker: object | None) -> list[str]:
        engine = _engine(reranker)
        await engine.write_turns(
            [
                _turn(1, "turtles walking"),
                _turn(2, "turtles again"),
                _turn(3, "turtles"),
            ]
        )
        result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
        return [hit.item_id for hit in result.hits]

    # The assertion compares against the unreranked order rather than a literal:
    # equal-scoring hits may fuse in any stable order, and this test is about the
    # reranker's effect, not about fusion's tie-breaking.
    baseline = asyncio.run(scenario(None))
    assert asyncio.run(scenario(_Reverse())) == list(reversed(baseline))


def test_reranker_failure_keeps_fused_order() -> None:
    async def scenario(reranker: object | None) -> list[str]:
        engine = _engine(reranker)
        await engine.write_turns([_turn(1, "turtles walking"), _turn(2, "turtles")])
        result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
        return [hit.item_id for hit in result.hits]

    baseline = asyncio.run(scenario(None))
    assert asyncio.run(scenario(_Reverse(explode=True))) == baseline


def test_facts_cannot_take_the_whole_note() -> None:
    async def scenario() -> tuple[int, int]:
        engine = _engine()
        await engine.write_turns([_turn(1, "turtles walked twice in total")])
        facts = [
            Fact(
                fact_id=f"f{index}",
                scope=SCOPE,
                kind=FactKind.WORLD,
                text=f"turtles note {index} " + "detail " * 8,
                created_at=NOW,
                source_turn_ids=("t1",),
            )
            for index in range(10)
        ]
        await engine.write_facts(facts)
        result = await engine.recall(
            RecallQuery(query="turtles", scope=SCOPE, max_tokens=200)
        )
        turns = sum(1 for hit in result.hits if hit.item_type is ItemType.TURN)
        return turns, len(result.hits)

    turns, total = asyncio.run(scenario())
    # 40% of 200 tokens is 80, enough for the one turn but not for the facts to
    # crowd it out entirely.
    assert turns >= 1
    assert total > turns


def test_engine_applies_combined_scoring_only_when_requested() -> None:
    class _Scored:
        async def rerank(
            self, query: str, hits: list[RecallHit], *, top_n: int
        ) -> list[RecallHit]:
            del query, top_n
            return [
                hits[0].model_copy(
                    update={"rerank_score": 2.0, "rerank_normalized": 0.82}
                ),
                hits[1].model_copy(
                    update={"rerank_score": 1.0, "rerank_normalized": 0.73}
                ),
            ]

    async def scenario(combined: bool) -> tuple[list[str], list[float | None]]:
        engine = _engine(_Scored())
        _ = await engine.write_turns([_turn(1, "turtles one"), _turn(2, "turtles two")])
        result = await engine.recall(
            RecallQuery(query="turtles", scope=SCOPE, combined_scoring=combined)
        )
        return [hit.item_id for hit in result.hits], [
            hit.combined_score for hit in result.hits
        ]

    plain_ids, plain_scores = asyncio.run(scenario(False))
    combined_ids, combined_scores = asyncio.run(scenario(True))
    assert plain_ids == combined_ids
    assert plain_scores == [None, None]
    assert all(score is not None for score in combined_scores)


def test_combined_scoring_uses_normalized_cross_encoder_and_proof_boosts() -> None:
    from app.modules.weftmem.engine import _apply_combined_scoring  # pyright: ignore[reportPrivateUsage]

    high_ce_low_proof = RecallHit(
        item_type=ItemType.FACT,
        item_id="ce-first",
        text="recent single fact",
        score=0.0,
        rerank_score=2.0,
        rerank_normalized=0.88,
        occurred_at=NOW,
        source_turn_ids=("t1",),
        tokens=10,
    )
    lower_ce_many_proofs = RecallHit(
        item_type=ItemType.OBSERVATION,
        item_id="proof-rich",
        text="many sources",
        score=0.0,
        rerank_score=1.9,
        rerank_normalized=0.87,
        occurred_at=NOW,
        source_turn_ids=("t1",),
        source_fact_ids=tuple(f"f{i}" for i in range(12)),
        tokens=10,
    )

    result = _apply_combined_scoring([high_ce_low_proof, lower_ce_many_proofs])

    assert result[0].item_id == "proof-rich"
    first, second = result[0].combined_score, result[1].combined_score
    assert first is not None and second is not None
    assert first > second


def test_combined_scoring_is_a_noop_when_cross_encoder_scores_are_missing() -> None:
    from app.modules.weftmem.engine import _apply_combined_scoring  # pyright: ignore[reportPrivateUsage]

    hits = [
        RecallHit(item_type=ItemType.FACT, item_id="b", text="b", score=0.2, tokens=1),
        RecallHit(item_type=ItemType.FACT, item_id="a", text="a", score=0.1, tokens=1),
    ]
    assert _apply_combined_scoring(hits) == hits


class _FakeCrossEncoder:
    """Stands in for sentence-transformers' CrossEncoder: one score per pair."""

    def __init__(self, scores: list[float]) -> None:
        self._scores = scores
        self.pairs: list[tuple[str, str]] = []

    def predict(
        self, pairs: list[tuple[str, str]], batch_size: int = 32
    ) -> list[float]:
        del batch_size
        self.pairs = list(pairs)
        return self._scores


def _plain_hit(item_id: str, score: float) -> RecallHit:
    return RecallHit(
        item_type=ItemType.FACT, item_id=item_id, text=item_id, score=score, tokens=1
    )


def test_cross_encoder_reranker_writes_scores_onto_frozen_hits() -> None:
    from app.modules.weftmem.adapters.rerank import CrossEncoderReranker

    async def scenario() -> tuple[list[RecallHit], _FakeCrossEncoder]:
        fake = _FakeCrossEncoder([0.1, 2.5, -1.0])
        reranker = CrossEncoderReranker()
        reranker._model = fake  # pyright: ignore[reportPrivateUsage]
        hits = [_plain_hit("a", 0.9), _plain_hit("b", 0.5), _plain_hit("c", 0.1)]
        return await reranker.rerank("q", hits, top_n=2), fake

    result, fake = asyncio.run(scenario())

    assert [hit.item_id for hit in result] == ["b", "a"]
    assert fake.pairs == [("q", "a"), ("q", "b"), ("q", "c")]
    assert [hit.rerank_score for hit in result] == [2.5, 0.1]
    # Raw scores outside [0, 1] are squashed through a sigmoid.
    normalized = [hit.rerank_normalized for hit in result]
    first, second = normalized
    assert first is not None and second is not None
    assert 0.0 < second < first < 1.0
    # Fused scores are the record of why a hit was a candidate: never rewritten.
    assert [hit.score for hit in result] == [0.5, 0.9]


def test_cross_encoder_reranker_keeps_calibrated_scores_and_fused_tie_break() -> None:
    from app.modules.weftmem.adapters.rerank import CrossEncoderReranker

    async def scenario() -> list[RecallHit]:
        reranker = CrossEncoderReranker()
        reranker._model = _FakeCrossEncoder([0.4, 0.4, 0.8])  # pyright: ignore[reportPrivateUsage]
        hits = [_plain_hit("a", 0.3), _plain_hit("b", 0.2), _plain_hit("c", 0.1)]
        return await reranker.rerank("q", hits, top_n=3)

    result = asyncio.run(scenario())

    assert [hit.item_id for hit in result] == ["c", "a", "b"]
    # Already within [0, 1], so normalization is the identity.
    assert [hit.rerank_normalized for hit in result] == [0.8, 0.4, 0.4]
