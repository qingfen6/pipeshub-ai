"""Prompt assembly shared by every system under test.

All three systems get the identical system prompt, so a score gap between
them can only come from what was recalled. The memory block, when there is
one, is a separate message placed immediately before the question: it is
context for this request, not part of the conversation history.
"""

from __future__ import annotations

import json

SYSTEM_PROMPT = (
    "Answer the user's question using only the memory and context provided "
    "with it. If that is not enough to answer, say clearly that you do not "
    "know. Do not guess and do not use outside knowledge."
)

_JUDGE_SYSTEM = (
    "You grade one answer against a gold answer. Reply with a single JSON "
    'object and nothing else: {"verdict": "correct|partial|wrong", "reason": '
    '"..."}.\n'
    "correct: the gold answer's key fact is present and nothing in the answer "
    "contradicts it. Extra explanation, extra context, or a longer phrasing "
    "does NOT demote a correct answer — graders that punish detail reward "
    "terse guessing.\n"
    "partial: only part of the gold facts is present, the answer is roughly "
    "right but imprecise (right month, wrong day), or it is correct on one "
    "gold fact and silent on another.\n"
    "wrong: it contradicts the gold answer, answers a different question, or "
    "says it does not know while the gold answer is available.\n"
    "Dates and numbers: accept equivalent surface forms that name the same "
    "moment (2023-05-20, 20 May 2023, May 20 2023), and accept a stated "
    "inference when it lands on the gold value. Judge the meaning, not the "
    "wording."
)

_CATEGORY5_NOTE = (
    "This question cannot be answered from the conversations. Grade the "
    "answer correct only if it clearly refuses or says the information is "
    "not available. Any specific answer, including one that happens to match "
    "the trap answer, is wrong."
)


def answer_messages(question: str, memory_block: str | None) -> list[dict[str, str]]:
    """System prompt, then the memory block, then the question.

    `memory_block` is a whole message of its own rather than folded into the
    question, so a test can see that it precedes the question and is not
    history. `None` (the nomem case) adds no message at all.
    """
    messages = [{"role": "system", "content": SYSTEM_PROMPT}]
    if memory_block:
        messages.append({"role": "system", "content": memory_block})
    messages.append({"role": "user", "content": question})
    return messages


def judge_messages(
    question: str, gold: str, candidate: str, *, category: int
) -> list[dict[str, str]]:
    """Ask the judge for exactly one JSON verdict.

    Category 5 has an empty gold answer and a trap answer; the note tells the
    judge that refusing is the correct behaviour, otherwise it would grade a
    refusal against nothing and call it wrong.
    """
    parts = [
        f"Question: {question}",
        f"Gold answer: {gold or '(none — the question is unanswerable)'}",
        f"Candidate answer: {candidate}",
    ]
    if category == 5:
        parts.append(_CATEGORY5_NOTE)
    return [
        {"role": "system", "content": _JUDGE_SYSTEM},
        {"role": "user", "content": "\n".join(parts)},
    ]


def verdict_schema() -> dict[str, str]:
    """The JSON shape the judge must return, kept here so parser and prompt
    cannot drift apart."""
    return {"verdict": "correct|partial|wrong", "reason": "..."}


def dumps_verdict(verdict: str, reason: str) -> str:
    """Render a verdict the way the judge is told to, for tests."""
    return json.dumps({"verdict": verdict, "reason": reason}, ensure_ascii=False)
