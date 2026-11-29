"""Aggregate per-question records into per-system, per-category metrics.

Kept separate from `judge.py` and `report.py` so the numbers can be unit
tested against hand-built records, without a judge or a report file."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field

__all__ = ["QuestionRecord", "SystemMetrics", "aggregate"]


@dataclass(frozen=True)
class QuestionRecord:
    """One graded question for one system. This is the harness-internal
    shape that `metrics.aggregate` consumes; `report.py` also writes it,
    one per line, as `results.jsonl`."""

    system: str
    question_id: str
    category: int
    verdict: str  # "correct" | "partial" | "wrong" | "unjudged"
    f1: float
    evidence_total: int
    evidence_hit: int
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float


@dataclass
class _CategoryTally:
    correct: int = 0
    partial: int = 0
    wrong: int = 0
    unjudged: int = 0
    f1_sum: float = 0.0
    f1_count: int = 0

    @property
    def total(self) -> int:
        return self.correct + self.partial + self.wrong + self.unjudged

    @property
    def mean_f1(self) -> float:
        return self.f1_sum / self.f1_count if self.f1_count else 0.0


@dataclass
class SystemMetrics:
    system: str
    by_category: dict[int, _CategoryTally] = field(default_factory=dict)
    evidence_total: int = 0
    evidence_hit: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms_sum: float = 0.0
    question_count: int = 0

    @property
    def evidence_hit_rate(self) -> float:
        """0.0 with zero gold-evidence questions, same as an empty-episode
        edge case: there is nothing to have hit."""
        return self.evidence_hit / self.evidence_total if self.evidence_total else 0.0

    @property
    def mean_latency_ms(self) -> float:
        return self.latency_ms_sum / self.question_count if self.question_count else 0.0

    def category_counts(self, category: int) -> tuple[int, int, int, int]:
        """(correct, partial, wrong, unjudged) for one category, zeros if the
        category was never seen."""
        tally = self.by_category.get(category)
        if tally is None:
            return (0, 0, 0, 0)
        return (tally.correct, tally.partial, tally.wrong, tally.unjudged)

    def mean_f1(self, category: int) -> float:
        tally = self.by_category.get(category)
        return tally.mean_f1 if tally is not None else 0.0

    def overall_mean_f1(self, *, exclude_category: int | None = 5) -> float:
        """LoCoMo F1 across categories other than the adversarial one by
        default; category 5 has no real gold answer, so its F1 would not
        mean the same thing and is reported separately by the caller."""
        total = 0.0
        count = 0
        for category, tally in self.by_category.items():
            if category == exclude_category:
                continue
            total += tally.f1_sum
            count += tally.f1_count
        return total / count if count else 0.0


def aggregate(records: list[QuestionRecord]) -> dict[str, SystemMetrics]:
    """One `SystemMetrics` per distinct `record.system`, in first-seen
    order of appearance (via `dict`, which preserves insertion order)."""
    by_system: dict[str, SystemMetrics] = {}
    for record in records:
        metrics = by_system.setdefault(record.system, SystemMetrics(record.system))
        tally = metrics.by_category.setdefault(record.category, _CategoryTally())
        if record.verdict == "correct":
            tally.correct += 1
        elif record.verdict == "partial":
            tally.partial += 1
        elif record.verdict == "wrong":
            tally.wrong += 1
        else:
            tally.unjudged += 1
        tally.f1_sum += record.f1
        tally.f1_count += 1

        metrics.evidence_total += record.evidence_total
        metrics.evidence_hit += record.evidence_hit
        metrics.prompt_tokens += record.prompt_tokens
        metrics.completion_tokens += record.completion_tokens
        metrics.latency_ms_sum += record.latency_ms
        metrics.question_count += 1
    return defaultdict(lambda: SystemMetrics(""), by_system)
