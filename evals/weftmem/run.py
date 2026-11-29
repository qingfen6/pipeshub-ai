"""CLI entry point: `python -m evals.weftmem.run`.

Loads episodes/questions, ingests each episode into each system, answers
every question, judges it, and writes `runs/<ts>/report.md` +
`results.jsonl`. `--dry-run` swaps in a canned in-process LLM so the whole
pipeline runs with no network and no key.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import sys
from pathlib import Path
from typing import TYPE_CHECKING

from evals.weftmem.harness.judge import f1_score, judge_answer
from evals.weftmem.harness.llm import (
    ANSWER_MODEL_ENV,
    DEFAULT_ANSWER_MODEL,
    DEFAULT_JUDGE_MODEL,
    JUDGE_MODEL_ENV,
    OpenAIChat,
)
from evals.weftmem.harness.report import (
    ResultRow,
    run_dir,
    write_report,
    write_results_jsonl,
)
from evals.weftmem.harness.systems import build_systems
from evals.weftmem.schema import EvalEpisode, EvalQuestion

if TYPE_CHECKING:
    from evals.weftmem.harness.llm import ChatClient
    from evals.weftmem.harness.systems import AnswerResult, System

__all__ = ["build_parser", "main"]


def _load_episodes(path: Path) -> list[EvalEpisode]:
    with path.open(encoding="utf-8") as handle:
        return [EvalEpisode.model_validate_json(line) for line in handle if line.strip()]


def _load_questions(path: Path) -> list[EvalQuestion]:
    with path.open(encoding="utf-8") as handle:
        return [EvalQuestion.model_validate_json(line) for line in handle if line.strip()]


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.run")
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--questions", required=True, type=Path)
    parser.add_argument(
        "--systems", required=True, help="comma-separated: weftmem,naive,nomem,pipeshub"
    )
    parser.add_argument("--limit", type=int, help="keep the first N episodes")
    parser.add_argument("--store", default="memory", choices=("memory", "neo4j"))
    parser.add_argument("--index", default="lexical", choices=("lexical", "qdrant"))
    # Experiment-only: unset means the product's own budget, so a sweep varies
    # one dimension and leaves the prompt wording alone.
    parser.add_argument(
        "--recall-tokens",
        type=int,
        default=None,
        help="override recall max_tokens for the weftmem system",
    )
    parser.add_argument(
        "--recall-hits",
        type=int,
        default=None,
        help="cap recall hits for the weftmem system (product default: no cap)",
    )
    parser.add_argument(
        "--retrieval-k",
        type=int,
        default=8,
        help="passages retrieved by the pipeshub (upstream) system",
    )
    parser.add_argument(
        "--chunk-turns",
        type=int,
        default=0,
        help="pipeshub system: 0 = one document per session, N = N turns per chunk",
    )
    parser.add_argument(
        "--keep-collections",
        action="store_true",
        help="pipeshub system: keep its eval_* collections after the run",
    )
    parser.add_argument(
        "--judge-votes",
        type=int,
        default=3,
        help="judge calls per question; the majority is reported (default 3)",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="use a canned in-process LLM; no network, no API key needed",
    )
    parser.add_argument("--out", type=Path, default=Path("runs"))
    parser.add_argument(
        "--dump-prompts",
        type=Path,
        default=None,
        help="write each request actually sent to <dir>/<system>/<question_id>.json",
    )
    return parser


class _DryRunUsage:
    def __init__(self, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens


class _DryRunChat:
    """Fixed, deterministic replies. Every answer call returns the same
    stand-in text; every judge call returns a fixed `partial` verdict JSON,
    so `--dry-run` exercises the full parse/aggregate/report path without
    ever meaning anything about real answer quality."""

    def __init__(self) -> None:
        self.calls = 0

    async def chat(
        self, messages: list[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, _DryRunUsage]:
        self.calls += 1
        is_judge = any("verdict" in m["content"] for m in messages if m["role"] == "system")
        text = (
            '{"verdict": "partial", "reason": "dry-run stub"}'
            if is_judge
            else "I don't know based on the given information."
        )
        return text, _DryRunUsage(prompt_tokens=10, completion_tokens=5)


def _dump_prompt(dump_dir: Path, system: str, question_id: str, produced: AnswerResult) -> None:
    """Record the request as sent, so injection can be checked after a real
    run. Written from the result the system returned, so it makes no API call
    and cannot differ from what the model saw."""
    target = dump_dir / system
    target.mkdir(parents=True, exist_ok=True)
    payload = {
        "messages": list(produced.messages),
        "model": produced.model,
        "note_tokens": produced.note_tokens,
    }
    (target / f"{question_id}.json").write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )


async def _run_question(
    system: System,
    question: EvalQuestion,
    *,
    judge_client: ChatClient,
    judge_model: str,
    judge_votes: int = 3,
    dump_dir: Path | None = None,
) -> ResultRow:
    produced = await system.answer(question)
    if dump_dir is not None:
        _dump_prompt(dump_dir, system.name, question.question_id, produced)
    verdict = await judge_answer(
        judge_client,
        judge_model,
        question.question,
        question.answer,
        produced.answer_text,
        category=question.category,
        votes=judge_votes,
    )
    f1 = 0.0 if question.category == 5 else f1_score(question.answer, produced.answer_text)
    return ResultRow(
        system=system.name,
        question_id=question.question_id,
        episode_id=question.episode_id,
        category=question.category,
        question=question.question,
        gold_answer=question.answer,
        candidate_answer=produced.answer_text,
        verdict=verdict.verdict,
        judge_reason=verdict.reason,
        f1=f1,
        recall_ids=produced.recall_ids,
        evidence_turn_ids=tuple(question.evidence_turn_ids),
        evidence_hit_ids=produced.evidence_turns,
        prompt_tokens=produced.prompt_tokens,
        completion_tokens=produced.completion_tokens,
        latency_ms=produced.latency_ms,
        note_tokens=produced.note_tokens,
        memory_chars=produced.memory_chars,
    )


async def _run_episode(
    episode: EvalEpisode,
    questions: list[EvalQuestion],
    systems: list[System],
    *,
    judge_client: ChatClient,
    judge_model: str,
    judge_votes: int = 3,
    dump_dir: Path | None = None,
) -> list[ResultRow]:
    rows: list[ResultRow] = []
    for system in systems:
        await system.ingest(episode)
        try:
            rows.extend(
                [
                    await _run_question(
                        system,
                        question,
                        judge_client=judge_client,
                        judge_model=judge_model,
                        judge_votes=judge_votes,
                        dump_dir=dump_dir,
                    )
                    for question in questions
                ]
            )
        finally:
            close = getattr(system, "close", None)
            if close is not None:
                await close()
    return rows


async def _amain(args: argparse.Namespace) -> int:
    episodes = _load_episodes(args.episodes)
    questions = _load_questions(args.questions)
    if args.limit is not None:
        episodes = episodes[: max(args.limit, 0)]
    kept_ids = {e.episode_id for e in episodes}
    questions = [q for q in questions if q.episode_id in kept_ids]

    system_names = [name.strip() for name in args.systems.split(",") if name.strip()]

    if args.dry_run:
        client: ChatClient = _DryRunChat()
        answer_model = "dry-run"
        judge_model = "dry-run"
    else:
        client = OpenAIChat()
        answer_model = _env_model(ANSWER_MODEL_ENV, DEFAULT_ANSWER_MODEL)
        judge_model = _env_model(JUDGE_MODEL_ENV, DEFAULT_JUDGE_MODEL)

    all_rows: list[ResultRow] = []
    for episode in episodes:
        episode_questions = [q for q in questions if q.episode_id == episode.episode_id]
        systems = build_systems(
            system_names,
            client,
            store=args.store,
            index=args.index,
            model=answer_model,
            recall_tokens=args.recall_tokens,
            recall_hits=args.recall_hits,
            retrieval_k=args.retrieval_k,
            chunk_turns=args.chunk_turns,
            keep_collections=args.keep_collections,
        )
        all_rows.extend(
            await _run_episode(
                episode,
                episode_questions,
                systems,
                judge_client=client,
                judge_model=judge_model,
                judge_votes=args.judge_votes,
                dump_dir=args.dump_prompts,
            )
        )
    out_dir = run_dir(args.out)
    write_results_jsonl(out_dir / "results.jsonl", all_rows)
    write_report(out_dir / "report.md", all_rows)
    sys.stdout.write(
        f"episodes={len(episodes)} questions_run={len(all_rows)} out={out_dir}\n"
    )
    return 0


def _env_model(var: str, default: str) -> str:
    import os  # local: this is the one place run.py touches the environment

    return os.environ.get(var, "").strip() or default


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return asyncio.run(_amain(args))


if __name__ == "__main__":
    raise SystemExit(main())
