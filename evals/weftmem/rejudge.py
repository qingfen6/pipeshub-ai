"""Re-grade a finished run with the current judge rubric, without re-answering.

The answers are saved, so a rubric fix can be measured against the same text:
the difference between "before" and "after" is the grading change alone, not a
change in the system under test. That is how a suspiciously low score gets
separated from a real one.

Usage:
    python -m evals.weftmem.rejudge --run evals/weftmem/runs/sweep_base/<stamp> \
        [--votes 3] [--out results.rejudged.jsonl]
"""

from __future__ import annotations

import argparse
import asyncio
import json
import os
import pathlib
import sys
from collections import Counter
from typing import Any

from evals.weftmem.harness.judge import judge_answer
from evals.weftmem.harness.llm import DEFAULT_JUDGE_MODEL, JUDGE_MODEL_ENV, OpenAIChat


def _read(path: pathlib.Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _counts(rows: list[dict[str, Any]]) -> dict[str, int]:
    return dict(Counter(str(row.get("verdict")) for row in rows))


async def _regrade(
    rows: list[dict[str, Any]], votes: int, model: str
) -> list[str]:
    client = OpenAIChat()
    changed: list[str] = []
    for row in rows:
        verdict = await judge_answer(
            client,
            model,
            row["question"],
            row["gold_answer"],
            row["candidate_answer"],
            category=row["category"],
            votes=votes,
        )
        if verdict.verdict != row.get("verdict"):
            changed.append(
                f"{row['question_id'][:8]} {row.get('verdict')} -> {verdict.verdict}"
            )
        row["verdict"] = verdict.verdict
        row["judge_reason"] = verdict.reason
    return changed


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.rejudge")
    parser.add_argument("--run", required=True, type=pathlib.Path)
    parser.add_argument("--votes", type=int, default=3)
    parser.add_argument("--out", default="results.rejudged.jsonl")
    args = parser.parse_args(argv)

    rows = _read(args.run / "results.jsonl")
    model = os.environ.get(JUDGE_MODEL_ENV) or DEFAULT_JUDGE_MODEL
    before = _counts(rows)

    changed = asyncio.run(_regrade(rows, args.votes, model))
    after = _counts(rows)

    sys.stdout.write(f"votes={args.votes} rows={len(rows)}\n")
    sys.stdout.write(f"before: {before}\n")
    sys.stdout.write(f"after : {after}\n")
    for line in changed:
        sys.stdout.write(f"  changed {line}\n")

    out = args.run / args.out
    out.write_text(
        "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows),
        encoding="utf-8",
        newline="\n",
    )
    sys.stdout.write(f"wrote {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
