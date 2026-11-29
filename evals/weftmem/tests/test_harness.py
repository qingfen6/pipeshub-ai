"""Harness tests. No network: every LLM call goes through `_FakeChat`."""

from __future__ import annotations

import json
from datetime import UTC, datetime
from typing import TYPE_CHECKING

import pytest

from evals.weftmem import run as run_module
from evals.weftmem.harness.judge import f1_score, is_abstention, judge_answer
from evals.weftmem.harness.metrics import QuestionRecord, aggregate
from evals.weftmem.harness.prompts import answer_messages, dumps_verdict
from evals.weftmem.harness.systems import NaiveSystem, NoMemSystem, WeftMemSystem
from evals.weftmem.schema import EvalEpisode, EvalQuestion, EvalSession, EvalTurn

if TYPE_CHECKING:
    from pathlib import Path

_WHEN = datetime(2023, 5, 8, 13, 56, tzinfo=UTC)


def _turn(turn_id: str, speaker: str, text: str) -> EvalTurn:
    return EvalTurn(turn_id=turn_id, session_id="session_1", speaker=speaker, text=text, occurred_at=_WHEN)


def _episode() -> EvalEpisode:
    turns = [
        _turn("t1", "Ann", "I adopted a cat named Whiskers last week."),
        _turn("t2", "Bob", "That's great, cats are wonderful pets."),
        _turn("t3", "Ann", "Whiskers loves chasing the red laser toy."),
    ]
    session = EvalSession(session_id="session_1", occurred_at=_WHEN, turns=turns)
    return EvalEpisode(episode_id="ep-test", sessions=[session])


def _question(**overrides: object) -> EvalQuestion:
    base = {
        "question_id": "q1",
        "episode_id": "ep-test",
        "question": "What is Ann's cat called?",
        "answer": "Whiskers",
        "category": 1,
        "evidence": ["D1:1"],
        "evidence_turn_ids": ["t1"],
        "adversarial_answer": None,
    }
    base.update(overrides)
    return EvalQuestion.model_validate(base)


class _FakeChat:
    """Returns one fixed text per call, records every request it saw."""

    def __init__(self, text: str = "Whiskers") -> None:
        self.text = text
        self.seen: list[list[dict[str, str]]] = []

    async def chat(
        self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, _Usage]:
        self.seen.append([dict(m) for m in messages])
        return self.text, _Usage()


class _Usage:
    prompt_tokens = 7
    completion_tokens = 3


class _JudgeChat:
    """Always answers with a fixed judge verdict JSON."""

    def __init__(self, verdict: str = "correct", reason: str = "ok") -> None:
        self._body = dumps_verdict(verdict, reason)
        self.calls = 0

    async def chat(
        self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, _Usage]:
        self.calls += 1
        return self._body, _Usage()


class _SequenceChat:
    """Returns a scripted sequence of verdicts, to exercise majority voting.

    A single fixed reply cannot show a split vote, and the split is exactly the
    case that must not inflate the score.
    """

    def __init__(self, verdicts: list[str]) -> None:
        self._verdicts = list(verdicts)
        self.calls = 0

    async def chat(
        self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, _Usage]:
        index = min(self.calls, len(self._verdicts) - 1)
        verdict = self._verdicts[index]
        self.calls += 1
        return dumps_verdict(verdict, f"vote {self.calls}"), _Usage()


class _BrokenJudgeChat:
    """Never returns parsable JSON, to exercise the unjudged fallback."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(
        self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, _Usage]:
        self.calls += 1
        return "sorry, I can't help with that", _Usage()


# --- D.1: memory block precedes the question and is not folded into history ---


def test_memory_block_precedes_question_and_is_separate_message() -> None:
    messages = answer_messages("What is the cat's name?", "- (2023-05-08, Ann) has a cat")
    roles = [m["role"] for m in messages]
    assert roles == ["system", "system", "user"]
    assert messages[-1]["content"] == "What is the cat's name?"
    assert "cat's name" not in messages[1]["content"]  # memory block is not the question
    assert messages[1]["content"] != messages[0]["content"]


def test_no_memory_block_when_none() -> None:
    messages = answer_messages("hello", None)
    assert [m["role"] for m in messages] == ["system", "user"]


@pytest.mark.asyncio
async def test_weftmem_system_puts_memory_before_question() -> None:
    client = _FakeChat()
    system = WeftMemSystem(client)
    await system.ingest(_episode())
    await system.answer(_question())
    [messages] = client.seen
    assert messages[-1]["content"] == "What is Ann's cat called?"
    assert len(messages) in (2, 3)
    if len(messages) == 3:
        assert "Whiskers" in messages[1]["content"] or "cat" in messages[1]["content"]


# --- D.2: nomem prompt carries no turn text at all ---


@pytest.mark.asyncio
async def test_nomem_prompt_has_no_turn_text() -> None:
    client = _FakeChat()
    system = NoMemSystem(client)
    await system.ingest(_episode())  # no-op, must not raise
    result = await system.answer(_question())
    [messages] = client.seen
    assert len(messages) == 2  # system prompt + question only
    joined = " ".join(m["content"] for m in messages)
    for forbidden in ("Whiskers", "laser toy", "wonderful pets"):
        assert forbidden not in joined
    assert result.recall_ids == ()
    assert result.evidence_turns == ()


@pytest.mark.asyncio
async def test_naive_system_retrieves_and_renders_turns() -> None:
    client = _FakeChat()
    system = NaiveSystem(client, top_k=2)
    await system.ingest(_episode())
    result = await system.answer(_question(question="Tell me about the cat named Whiskers"))
    [messages] = client.seen
    assert len(messages) == 3
    assert "Whiskers" in messages[1]["content"]
    assert "t1" in result.recall_ids
    assert result.evidence_turns == ("t1",)


# --- D.3: category 5 abstention vs. fabrication ---


def test_abstention_detection() -> None:
    assert is_abstention("I don't know based on the given information.")
    assert is_abstention("There is no mention of that in the conversation.")
    assert not is_abstention("They went to Paris in July 2022.")


@pytest.mark.asyncio
async def test_category5_abstention_goes_to_the_judge() -> None:
    # One decider: the judge is asked even when the wording looks like a
    # refusal, so the criterion cannot drift between code and prompt.
    judge = _JudgeChat(verdict="correct", reason="abstained")
    verdict = await judge_answer(
        judge,
        "judge-model",
        "When did this happen?",
        "",
        "I don't know.",
        category=5,
        votes=1,
    )
    assert verdict.verdict == "correct"
    assert judge.calls == 1


@pytest.mark.asyncio
async def test_category5_unparsable_judge_falls_back_to_the_keyword_test() -> None:
    judge = _BrokenJudgeChat()
    verdict = await judge_answer(
        judge, "judge-model", "When did this happen?", "", "I don't know.", category=5
    )
    assert verdict.verdict == "correct"
    assert "keyword" in verdict.reason


@pytest.mark.asyncio
async def test_category5_fabrication_is_wrong_via_judge() -> None:
    judge = _JudgeChat(verdict="wrong", reason="invented a date")
    verdict = await judge_answer(
        judge,
        "judge-model",
        "When did this happen?",
        "",
        "It happened on 3 June 2023.",
        category=5,
        votes=1,
    )
    assert verdict.verdict == "wrong"
    assert judge.calls == 1


@pytest.mark.asyncio
async def test_majority_of_three_votes_wins() -> None:
    judge = _SequenceChat(["correct", "correct", "wrong"])
    verdict = await judge_answer(
        judge, "judge-model", "Q", "gold", "candidate", category=2, votes=3
    )
    assert verdict.verdict == "correct"
    assert judge.calls == 3


@pytest.mark.asyncio
async def test_a_split_vote_resolves_to_partial() -> None:
    # A noisy judge must not be able to inflate the score on a small sample.
    judge = _SequenceChat(["correct", "wrong"])
    verdict = await judge_answer(
        judge, "judge-model", "Q", "gold", "candidate", category=2, votes=2
    )
    assert verdict.verdict == "partial"


# --- D.4: F1 ---


def test_f1_exact_match_is_one() -> None:
    assert f1_score("Whiskers", "Whiskers") == pytest.approx(1.0)


def test_f1_partial_overlap() -> None:
    score = f1_score("a red cat named Whiskers", "a cat named Whiskers")
    assert 0.0 < score < 1.0


def test_f1_no_overlap_is_zero() -> None:
    assert f1_score("Whiskers", "Paris") == 0.0


def test_f1_both_empty_is_one_one_empty_is_zero() -> None:
    assert f1_score("", "") == 1.0
    assert f1_score("Whiskers", "") == 0.0
    assert f1_score("", "Whiskers") == 0.0


# --- D.5: evidence hit rate ---


@pytest.mark.asyncio
async def test_evidence_hit_rate_counts_gold_ids_recalled() -> None:
    client = _FakeChat()
    system = NaiveSystem(client, top_k=3)
    await system.ingest(_episode())
    result = await system.answer(_question(evidence_turn_ids=["t1", "t3"]))
    assert set(result.evidence_turns) <= {"t1", "t3"}
    assert len(result.evidence_turns) >= 1  # both are in-episode and top_k covers all turns


def test_aggregate_evidence_hit_rate() -> None:
    records = [
        QuestionRecord("weftmem", "q1", 1, "correct", 1.0, 2, 1, 10, 5, 100.0),
        QuestionRecord("weftmem", "q2", 2, "wrong", 0.0, 1, 0, 10, 5, 100.0),
        QuestionRecord("nomem", "q1", 1, "wrong", 0.0, 2, 0, 10, 5, 100.0),
    ]
    by_system = aggregate(records)
    assert by_system["weftmem"].evidence_hit_rate == pytest.approx(1 / 3)
    assert by_system["nomem"].evidence_hit_rate == 0.0


# --- D.6: judge non-JSON reply degrades to unjudged ---


@pytest.mark.asyncio
async def test_judge_non_json_reply_is_unjudged_after_retry() -> None:
    judge = _BrokenJudgeChat()
    verdict = await judge_answer(
        judge,
        "judge-model",
        "q",
        "gold",
        "some candidate answer",
        category=1,
        votes=1,
    )
    assert verdict.verdict == "unjudged"
    assert judge.calls == 2  # one try, one retry, both failed


@pytest.mark.asyncio
async def test_judge_parses_json_wrapped_in_prose() -> None:
    class _WrappedChat:
        async def chat(
            self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
        ) -> tuple[str, _Usage]:
            return 'Sure, here you go: {"verdict": "partial", "reason": "close"}', _Usage()

    verdict = await judge_answer(
        _WrappedChat(), "judge-model", "q", "gold", "candidate", category=1
    )
    assert verdict.verdict == "partial"


# --- full --dry-run pipeline ---


def test_dry_run_full_pipeline(tmp_path: Path) -> None:
    ep_path = tmp_path / "ep.jsonl"
    q_path = tmp_path / "ep.questions.jsonl"
    ep_path.write_text(_episode().model_dump_json() + "\n", encoding="utf-8")
    q_path.write_text(_question().model_dump_json() + "\n", encoding="utf-8")
    out_dir = tmp_path / "runs"

    code = run_module.main(
        [
            "--episodes", str(ep_path),
            "--questions", str(q_path),
            "--systems", "weftmem,naive,nomem",
            "--dry-run",
            "--out", str(out_dir),
        ]
    )
    assert code == 0

    [run_subdir] = list(out_dir.iterdir())
    report = (run_subdir / "report.md").read_text(encoding="utf-8")
    results = (run_subdir / "results.jsonl").read_text(encoding="utf-8").splitlines()

    assert "## weftmem" in report
    assert "## naive" in report
    assert "## nomem" in report
    assert len(results) == 3  # one question x three systems
    for line in results:
        assert "WEFTMEM_EVAL_API_KEY" not in line


# --- auditability: --dump-prompts and note_tokens / memory_chars ---


def test_dump_prompts_writes_one_file_per_system_and_question(tmp_path: Path) -> None:
    ep_path = tmp_path / "ep.jsonl"
    q_path = tmp_path / "ep.questions.jsonl"
    ep_path.write_text(_episode().model_dump_json() + "\n", encoding="utf-8")
    q_path.write_text(_question().model_dump_json() + "\n", encoding="utf-8")
    dump_dir = tmp_path / "dump"

    code = run_module.main(
        [
            "--episodes", str(ep_path),
            "--questions", str(q_path),
            "--systems", "weftmem,naive,nomem",
            "--dry-run",
            "--out", str(tmp_path / "runs"),
            "--dump-prompts", str(dump_dir),
        ]
    )
    assert code == 0

    for system in ("weftmem", "naive", "nomem"):
        payload = json.loads((dump_dir / system / "q1.json").read_text(encoding="utf-8"))
        assert set(payload) == {"messages", "model", "note_tokens"}
        assert payload["messages"][-1]["content"] == "What is Ann's cat called?"
    nomem = json.loads((dump_dir / "nomem" / "q1.json").read_text(encoding="utf-8"))
    assert len(nomem["messages"]) == 2
    assert nomem["note_tokens"] == 0
    weftmem = json.loads((dump_dir / "weftmem" / "q1.json").read_text(encoding="utf-8"))
    assert len(weftmem["messages"]) == 3
    assert "Whiskers" in weftmem["messages"][1]["content"]


def test_dump_prompts_is_off_by_default(tmp_path: Path) -> None:
    ep_path = tmp_path / "ep.jsonl"
    q_path = tmp_path / "ep.questions.jsonl"
    ep_path.write_text(_episode().model_dump_json() + "\n", encoding="utf-8")
    q_path.write_text(_question().model_dump_json() + "\n", encoding="utf-8")
    out_dir = tmp_path / "runs"
    run_module.main(
        [
            "--episodes", str(ep_path),
            "--questions", str(q_path),
            "--systems", "nomem",
            "--dry-run",
            "--out", str(out_dir),
        ]
    )
    assert not list(tmp_path.glob("**/nomem/q1.json"))


@pytest.mark.asyncio
async def test_note_tokens_zero_for_nomem_and_positive_for_weftmem() -> None:
    nomem = NoMemSystem(_FakeChat())
    await nomem.ingest(_episode())
    bare = await nomem.answer(_question())
    assert bare.note_tokens == 0
    assert bare.memory_chars == 0

    weftmem = WeftMemSystem(_FakeChat())
    await weftmem.ingest(_episode())
    recalled = await weftmem.answer(_question())
    assert recalled.note_tokens > 0
    assert recalled.memory_chars > 0
    # English text is roughly 4 chars/token; note_tokens must track
    # memory_chars, not just be some unrelated positive number.
    assert recalled.note_tokens < recalled.memory_chars


def test_results_jsonl_has_new_fields_and_keeps_old_ones(tmp_path: Path) -> None:
    ep_path = tmp_path / "ep.jsonl"
    q_path = tmp_path / "ep.questions.jsonl"
    ep_path.write_text(_episode().model_dump_json() + "\n", encoding="utf-8")
    q_path.write_text(_question().model_dump_json() + "\n", encoding="utf-8")
    out_dir = tmp_path / "runs"
    run_module.main(
        [
            "--episodes", str(ep_path),
            "--questions", str(q_path),
            "--systems", "weftmem,nomem",
            "--dry-run",
            "--out", str(out_dir),
        ]
    )
    [run_subdir] = list(out_dir.iterdir())
    rows = [
        json.loads(line)
        for line in (run_subdir / "results.jsonl").read_text(encoding="utf-8").splitlines()
    ]
    by_system = {row["system"]: row for row in rows}
    for row in rows:
        assert {"note_tokens", "memory_chars", "prompt_tokens", "latency_ms"} <= set(row)
    assert by_system["nomem"]["note_tokens"] == 0
    assert by_system["nomem"]["memory_chars"] == 0
    assert by_system["weftmem"]["note_tokens"] > 0
    assert by_system["weftmem"]["memory_chars"] > 0


# --- B3': PipesHubNativeSystem offline unit tests ---


def test_render_turns_format() -> None:
    """Each turn renders as `- (date, speaker) text` on its own line."""
    from evals.weftmem.harness.pipeshub_native import render_turns

    turns = [
        _turn("t1", "Ann", "hello"),
        _turn("t2", "Bob", "world"),
    ]
    result = render_turns(turns)
    lines = result.splitlines()
    assert len(lines) == 2
    assert lines[0].startswith("- (2023-05-08, Ann)")
    assert lines[1].startswith("- (2023-05-08, Bob)")
    assert "hello" in lines[0]
    assert "world" in lines[1]


def test_chunk_session_whole_session_when_zero() -> None:
    """chunk_turns=0 returns one chunk covering all turns."""
    from evals.weftmem.harness.pipeshub_native import chunk_session

    session = _episode().sessions[0]  # 3 turns
    chunks = chunk_session(session, 0)
    assert len(chunks) == 1
    assert len(chunks[0][1]) == 3


def test_chunk_session_splits_by_n() -> None:
    """chunk_turns=2 produces ceil(3/2)=2 chunks with correct lengths."""
    from evals.weftmem.harness.pipeshub_native import chunk_session

    session = _episode().sessions[0]  # 3 turns
    chunks = chunk_session(session, 2)
    assert len(chunks) == 2
    assert len(chunks[0][1]) == 2
    assert len(chunks[1][1]) == 1


def test_build_payload_required_metadata_fields() -> None:
    """build_payload includes orgId, user_id, session_id, text, turn_ids."""
    from evals.weftmem.harness.pipeshub_native import build_payload

    turns = list(_episode().sessions[0].turns)
    payload = build_payload("ep-test", "session_1", 0, turns)
    meta = payload["metadata"]
    assert meta["orgId"] == "eval-org"
    assert meta["user_id"] == "eval-ep-test"
    assert meta["session_id"] == "session_1"
    assert "text" in meta
    assert isinstance(meta["turn_ids"], list)
    assert len(meta["turn_ids"]) == len(turns)


class _FakeEmbedder:
    dim = 4

    async def aembed_documents(self, texts: list[str]) -> list[list[float]]:
        return [[1.0, 0.0, 0.0, 0.0] for _ in texts]

    async def aembed_query(self, text: str) -> list[float]:
        return [1.0, 0.0, 0.0, 0.0]


class _Hit:
    def __init__(self, turn_ids: list[str], text: str) -> None:
        self.payload = {"metadata": {"turn_ids": turn_ids, "text": text}}


class _FakeProvider:
    """Records the search request so K and the org filter can be asserted."""

    def __init__(self) -> None:
        self.created: list[tuple[str, object]] = []
        self.points: list[object] = []
        self.requests: list[object] = []
        self.deleted: list[str] = []

    async def collection_exists(self, name: str) -> bool:
        return False

    async def delete_collection(self, name: str) -> None:
        self.deleted.append(name)

    async def create_collection(self, name: str, config: object) -> None:
        self.created.append((name, config))

    async def upsert_points(self, name: str, points: list[object]) -> None:
        self.points.extend(points)

    async def filter_collection(self, *, must: dict[str, str]) -> dict[str, str]:
        return must

    async def query_nearest_points(
        self, collection: str, requests: list[object]
    ) -> list[list[_Hit]]:
        self.requests.extend(requests)
        return [[_Hit(["t1"], "- (2023-05-08, Ann) I adopted a cat named Whiskers")]]


@pytest.mark.asyncio
async def test_payload_fields_and_retrieval_k_are_passed_through() -> None:
    """Ingest writes the pinned payload fields; answer forwards K and the filter."""
    from evals.weftmem.harness.pipeshub_native import PipesHubNativeSystem

    provider = _FakeProvider()
    system = PipesHubNativeSystem(
        _FakeChat(),
        retrieval_k=5,
        provider=provider,
        embedder=_FakeEmbedder(),
    )
    await system.ingest(_episode())
    [point] = provider.points
    meta = point.payload["metadata"]
    assert meta["orgId"] == "eval-org"
    assert meta["user_id"] == "eval-ep-test"
    assert meta["session_id"] == "session_1"
    assert meta["text"].startswith("- (2023-05-08, Ann)")
    assert "Whiskers" in meta["text"]
    assert provider.created[0][1].embedding_size == 4
    assert provider.created[0][1].enable_sparse is False

    result = await system.answer(_question())
    [request] = provider.requests
    assert request.limit == 5
    assert request.filter == {
        "metadata.orgId": "eval-org",
        "metadata.user_id": "eval-ep-test",
    }
    assert request.text_query == "What is Ann's cat called?"
    assert request.with_payload is True
    assert result.evidence_turns == ("t1",)
    assert "Whiskers" in result.messages[1]["content"]

    await system.close()
    assert provider.deleted == ["eval_ep_test"]


def test_collection_name_safe_chars() -> None:
    """collection_name turns episode ids with hyphens into valid Qdrant names."""
    from evals.weftmem.harness.pipeshub_native import collection_name

    name = collection_name("ep-conv-26")
    assert name.startswith("eval_")
    assert "-" not in name
