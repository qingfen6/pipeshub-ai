"""Judging: call the judge model, parse its verdict, detect abstention.

Category 5 questions are unanswerable by construction (empty gold answer,
an `adversarial_answer` trap). Correctness there is about refusing; the judge
prompt carries that rule and the keyword test only rescues an unparsable reply.
"""

from __future__ import annotations

import json
import re
from collections import Counter
from dataclasses import dataclass
from typing import TYPE_CHECKING

from evals.weftmem.harness.prompts import judge_messages

if TYPE_CHECKING:
    from evals.weftmem.harness.llm import ChatClient

__all__ = ["Verdict", "f1_score", "is_abstention", "judge_answer"]

#: Any of these phrases, case-insensitive, counts as a refusal. English only:
#: the dataset and the answer model's instructions are English.
_ABSTAIN_PATTERNS = (
    r"\bi do(n't| not) know\b",
    r"\bi'?m not sure\b",
    r"\bno (information|evidence|mention)\b",
    r"\b(not|isn't) (mentioned|available|provided|enough information)\b",
    r"\bcannot (determine|answer|find)\b",
    r"\bunable to (determine|answer|find)\b",
    r"\bdoes not (say|mention|specify)\b",
)
_ABSTAIN_RE = re.compile("|".join(_ABSTAIN_PATTERNS), re.IGNORECASE)

_STOPWORDS = frozenset(
    "a an the is are was were be been being of to in on at for with and or "
    "this that these those it its as by".split()
)


def is_abstention(answer_text: str) -> bool:
    """Keyword check for "the model declined to answer". Cheap and
    conservative: it only needs to catch the common refusal phrasings the
    answer model is instructed to use, not every paraphrase."""
    return bool(_ABSTAIN_RE.search(answer_text))


@dataclass(frozen=True)
class Verdict:
    verdict: str  # "correct" | "partial" | "wrong" | "unjudged"
    reason: str


async def judge_answer(
    client: ChatClient,
    model: str,
    question: str,
    gold: str,
    candidate: str,
    *,
    category: int,
    votes: int = 3,
) -> Verdict:
    """The judge decides every question, including category 5.

    Category 5 asks for something the conversation never said, so abstaining is
    correct and a concrete answer is wrong; that rule is in the judge prompt.
    The keyword test only rescues an unparsable judge reply, so the criterion
    stays with one decider instead of two that can disagree.

    Several votes are taken because one judge call moves a single question by
    ten points on a ten-question sample; the majority is the number we report.
    """
    collected: list[Verdict] = []
    for _ in range(max(votes, 1)):
        verdict = await _ask_judge(client, model, question, gold, candidate, category)
        if verdict is not None:
            collected.append(verdict)
    if collected:
        return _majority(collected)
    if category == 5:
        if is_abstention(candidate):
            return Verdict(
                "correct", "judge unparsable; keyword test saw an abstention"
            )
        return Verdict("wrong", "judge unparsable; answer states a concrete fact")
    return Verdict("unjudged", "judge reply was not parsable JSON after retry")


def _majority(verdicts: list[Verdict]) -> Verdict:
    """Most common grade; a split vote resolves to `partial`.

    Resolving every tie to `partial` keeps a noisy judge from inflating the
    score, which is the failure mode that matters when the sample is small.
    """
    counts = Counter(verdict.verdict for verdict in verdicts)
    if len(counts) == 1:
        return verdicts[0]
    top = max(counts.values())
    winners = [name for name, count in counts.items() if count == top]
    chosen = "partial" if len(winners) > 1 else winners[0]
    reason = next(
        (v.reason for v in verdicts if v.verdict == chosen),
        f"votes {dict(counts)}",
    )
    return Verdict(chosen, f"majority of {len(verdicts)} ({dict(counts)}): {reason}")


async def _ask_judge(
    client: ChatClient,
    model: str,
    question: str,
    gold: str,
    candidate: str,
    category: int,
) -> Verdict | None:
    messages = judge_messages(question, gold, candidate, category=category)
    for _ in range(2):  # one try, one retry
        text, _usage = await client.chat(messages, model, temperature=0)
        parsed = _parse_verdict(text)
        if parsed is not None:
            return parsed
    return None


def _parse_verdict(text: str) -> Verdict | None:
    """Judges sometimes wrap JSON in prose or a code fence; pull out the
    first `{...}` object before giving up on it."""
    candidate = text.strip()
    match = re.search(r"\{.*\}", candidate, re.DOTALL)
    if match is not None:
        candidate = match.group(0)
    try:
        data = json.loads(candidate)
    except json.JSONDecodeError:
        return None
    if not isinstance(data, dict):
        return None
    verdict = data.get("verdict")
    reason = data.get("reason", "")
    if verdict not in ("correct", "partial", "wrong"):
        return None
    return Verdict(str(verdict), str(reason))


def _tokens(text: str) -> list[str]:
    """LoCoMo's own scorer: lowercase word tokens, punctuation dropped,
    stopwords kept out of the token set used for overlap (matching the
    published LoCoMo F1 script)."""
    words = re.findall(r"[a-z0-9]+", text.lower())
    return [w for w in words if w not in _STOPWORDS]


def f1_score(gold: str, candidate: str) -> float:
    """Token-level F1 between gold and candidate, LoCoMo-style. Two empty
    token sets count as a perfect match (both said nothing meaningful);
    one empty and one not is a total miss."""
    gold_tokens = _tokens(gold)
    candidate_tokens = _tokens(candidate)
    if not gold_tokens and not candidate_tokens:
        return 1.0
    if not gold_tokens or not candidate_tokens:
        return 0.0
    gold_counts: dict[str, int] = {}
    for token in gold_tokens:
        gold_counts[token] = gold_counts.get(token, 0) + 1
    overlap = 0
    remaining = dict(gold_counts)
    for token in candidate_tokens:
        if remaining.get(token, 0) > 0:
            overlap += 1
            remaining[token] -= 1
    if overlap == 0:
        return 0.0
    precision = overlap / len(candidate_tokens)
    recall = overlap / len(gold_tokens)
    return 2 * precision * recall / (precision + recall)
