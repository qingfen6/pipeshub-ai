"""Write `runs/<timestamp>/report.md` and `results.jsonl`.

`results.jsonl` is the source of truth (one line per graded question);
`report.md` is a rendering of `metrics.aggregate` over it. Never writes an
API key: the fields here are question text, answers, verdicts, ids, token
counts and latency, nothing from the environment.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path  # noqa: TC003 - used at runtime (type hints evaluated eagerly below)
from typing import TYPE_CHECKING

from evals.weftmem.harness.metrics import QuestionRecord, SystemMetrics, aggregate

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = ["ResultRow", "run_dir", "write_report", "write_results_jsonl"]

_CATEGORIES = (1, 2, 3, 4, 5)


@dataclass(frozen=True)
class ResultRow:
    """One graded question, as written to `results.jsonl`."""

    system: str
    question_id: str
    episode_id: str
    category: int
    question: str
    gold_answer: str
    candidate_answer: str
    verdict: str
    judge_reason: str
    f1: float
    recall_ids: tuple[str, ...]
    evidence_turn_ids: tuple[str, ...]
    evidence_hit_ids: tuple[str, ...]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    # Appended after the original fields so existing readers of results.jsonl
    # keep working; defaults let older call sites build a row unchanged.
    note_tokens: int = 0
    memory_chars: int = 0

    def to_record(self) -> QuestionRecord:
        return QuestionRecord(
            system=self.system,
            question_id=self.question_id,
            category=self.category,
            verdict=self.verdict,
            f1=self.f1,
            evidence_total=len(self.evidence_turn_ids),
            evidence_hit=len(self.evidence_hit_ids),
            prompt_tokens=self.prompt_tokens,
            completion_tokens=self.completion_tokens,
            latency_ms=self.latency_ms,
        )


def run_dir(base: Path, *, now: datetime | None = None) -> Path:
    """`base/<UTC timestamp>`, created on demand. A fixed `now` makes the
    path deterministic for tests."""
    stamp = (now or datetime.now(UTC)).strftime("%Y%m%dT%H%M%SZ")
    path = base / stamp
    path.mkdir(parents=True, exist_ok=True)
    return path


def write_results_jsonl(path: Path, rows: Sequence[ResultRow]) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(json.dumps(asdict(row), ensure_ascii=False) + "\n")


def write_report(path: Path, rows: Sequence[ResultRow]) -> None:
    records = [row.to_record() for row in rows]
    by_system = aggregate(records)
    lines = ["# WeftMem M1 report", "", f"Questions graded: {len(rows)}", ""]
    for system in dict.fromkeys(row.system for row in rows):
        lines.extend(_system_section(system, by_system[system]))
    path.write_text("\n".join(lines) + "\n", encoding="utf-8")


def _system_section(system: str, metrics: SystemMetrics) -> list[str]:
    lines = [
        f"## {system}",
        "",
        "| category | correct | partial | wrong | unjudged | mean F1 |",
        "| --- | --- | --- | --- | --- | --- |",
    ]
    for category in _CATEGORIES:
        correct, partial, wrong, unjudged = metrics.category_counts(category)
        lines.append(
            f"| {category} | {correct} | {partial} | {wrong} | {unjudged} | "
            f"{metrics.mean_f1(category):.3f} |"
        )
    lines.append("")
    lines.append(f"- Overall mean F1 (categories 1-4): {metrics.overall_mean_f1():.3f}")
    lines.append(f"- Category 5 mean F1 (reported separately): {metrics.mean_f1(5):.3f}")
    lines.append(f"- Evidence hit rate: {metrics.evidence_hit_rate:.3f}")
    lines.append(
        f"- Tokens (prompt/completion total): {metrics.prompt_tokens}/"
        f"{metrics.completion_tokens}"
    )
    lines.append(f"- Mean latency: {metrics.mean_latency_ms:.1f} ms")
    lines.append("")
    return lines
