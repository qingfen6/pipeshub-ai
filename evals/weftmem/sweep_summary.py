"""Summarize several eval runs side by side (one table row per run).

Answers the sweep question "does capping recall help?": for each run it reports
grading counts, the evidence hit rate the run itself recorded, how many
questions actually had their gold evidence inside the rendered memory block,
and the token/latency cost.

Usage:
    python -m evals.weftmem.sweep_summary --runs runs/sweep_base,runs/sweep_16 \
        --episodes evals/weftmem/data/ep_conv26.jsonl
    (a run's dump dir is looked up as <run>/../<run.name>_dump)
"""

from __future__ import annotations

import argparse
import json
import pathlib
import sys
from typing import Any

from evals.weftmem.inspect import _appears, _note_text, _turn_texts


def _rows(run: pathlib.Path) -> list[dict[str, Any]]:
    path = run / "results.jsonl"
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def _episodes(path: pathlib.Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")
    return [json.loads(line) for line in raw.splitlines() if line.strip()]


def summarize(
    run: pathlib.Path, dump: pathlib.Path, texts: dict[str, str], system: str
) -> dict[str, Any]:
    rows = [row for row in _rows(run) if row["system"] == system]
    counts = {"correct": 0, "partial": 0, "wrong": 0, "unjudged": 0}
    evidence_hits: list[float] = []
    in_note = 0
    graded = 0
    for row in rows:
        counts[row.get("verdict", "unjudged")] = (
            counts.get(row.get("verdict", "unjudged"), 0) + 1
        )
        evidence = row.get("evidence_turn_ids") or []
        if evidence:
            hit = set(evidence) & set(row.get("recall_ids") or [])
            evidence_hits.append(len(hit) / len(evidence))
            gold_texts = [texts.get(tid, "") for tid in evidence]
            note = _note_text(dump, system, row["question_id"])
            if any(_appears(text, note) for text in gold_texts if text):
                in_note += 1
            graded += 1
    return {
        "run": run.name,
        "questions": len(rows),
        "counts": counts,
        "evidence_rate": (
            sum(evidence_hits) / len(evidence_hits) if evidence_hits else 0.0
        ),
        "in_note": in_note,
        "graded_with_evidence": graded,
        "note_tokens": (
            sum(row.get("note_tokens", 0) for row in rows) / len(rows) if rows else 0
        ),
        "prompt_tokens": (
            sum(row.get("prompt_tokens", 0) for row in rows) / len(rows) if rows else 0
        ),
        "latency_ms": (
            sum(row.get("latency_ms", 0) for row in rows) / len(rows) if rows else 0
        ),
    }


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.sweep_summary")
    parser.add_argument("--runs", required=True, help="comma-separated run dirs")
    parser.add_argument("--episodes", required=True, type=pathlib.Path)
    parser.add_argument("--system", default="weftmem")
    args = parser.parse_args(argv)

    texts = _turn_texts(_episodes(args.episodes))
    lines = [
        "| run | correct | partial | wrong | evidence rate | evidence in note "
        "| note tokens | prompt tokens | latency ms |",
        "| --- | --- | --- | --- | --- | --- | --- | --- | --- |",
    ]
    for raw_run in args.runs.split(","):
        run = pathlib.Path(raw_run.strip())
        # Runs live at <out>/<name>/<stamp>, and the dump dir is a sibling of
        # <name>, so the stamp level has to be skipped.
        dump = run.parent.parent / f"{run.parent.name}_dump"
        stats = summarize(run, dump, texts, args.system)
        counts = stats["counts"]
        lines.append(
            f"| {stats['run']} | {counts.get('correct', 0)} | "
            f"{counts.get('partial', 0)} | {counts.get('wrong', 0)} | "
            f"{stats['evidence_rate']:.3f} | {stats['in_note']}"
            f"/{stats['graded_with_evidence']} | {stats['note_tokens']:.0f} | "
            f"{stats['prompt_tokens']:.0f} | {stats['latency_ms']:.0f} |"
        )
    table = "\n".join(lines)
    sys.stdout.write(table + "\n")
    out = pathlib.Path(args.runs.split(",")[0].strip()).parent / "sweep_summary.md"
    out.write_text(table + "\n", encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {out}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
