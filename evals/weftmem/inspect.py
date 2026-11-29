"""Turn an eval run into a reviewable case-by-case report.

Answers three questions without spending another API call:

1. What did each system actually answer, and how was it graded?
2. Was the gold evidence retrieved, and did it survive into the memory block?
   A question whose evidence was retrieved but never rendered points at the
   token budget, not at retrieval.
3. How close are the caps to binding (memory block size vs the 1500-token
   packing budget)?

Usage:
    python -m evals.weftmem.inspect --run evals/weftmem/runs/<name>/<stamp> \
        --episodes evals/weftmem/data/ep_conv26.jsonl \
        --dump evals/weftmem/runs/<name>_dump
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import sys
from typing import Any

NOTE_BUDGET_TOKENS = 1500
_SNIPPET = 48


def _load_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    try:
        text = path.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")
    rows: list[dict[str, Any]] = []
    for line in text.splitlines():
        if not line.strip():
            continue
        try:
            rows.append(json.loads(line))
        except json.JSONDecodeError:
            continue
    return rows


def _turn_texts(episodes: list[dict[str, Any]]) -> dict[str, str]:
    """turn_id -> text, so an evidence id can be looked for in the note."""
    texts: dict[str, str] = {}
    for episode in episodes:
        for session in episode.get("sessions", []):
            for turn in session.get("turns", []):
                texts[turn["turn_id"]] = turn.get("text", "")
    return texts


def _normalize(text: str) -> str:
    return re.sub(r"\s+", " ", text).strip().lower()


def _appears(needle: str, haystack: str) -> bool:
    snippet = _normalize(needle)[:_SNIPPET]
    return bool(snippet) and snippet in _normalize(haystack)


def _note_text(dump: pathlib.Path, system: str, question_id: str) -> str:
    path = dump / system / f"{question_id}.json"
    if not path.exists():
        return ""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return ""
    parts = [
        message.get("content", "")
        for message in doc.get("messages", [])
        if message.get("role") != "user"
    ]
    return "\n".join(parts)


def _diagnose(row: dict[str, Any], evidence_in_note: list[bool]) -> str:
    verdict = row.get("verdict")
    if verdict == "correct":
        return "correct"
    if not row.get("evidence_turn_ids"):
        return "no gold evidence to check"
    if not row.get("recall_ids"):
        return "nothing retrieved"
    if any(evidence_in_note):
        return "evidence was in the note, answer still wrong (reasoning/format)"
    if row.get("evidence_hit_ids"):
        return "evidence retrieved but dropped by the packing budget"
    return "evidence never retrieved (ranking)"


def build(run: pathlib.Path, episodes_path: pathlib.Path, dump: pathlib.Path) -> str:
    rows = _load_jsonl(run / "results.jsonl")
    episodes = _load_jsonl(episodes_path)
    texts = _turn_texts(episodes)
    by_question: dict[str, dict[str, dict[str, Any]]] = {}
    for row in rows:
        by_question.setdefault(row["question_id"], {})[row["system"]] = row

    lines = ["# Eval case review", ""]
    capped = 0
    for question_id, systems in by_question.items():
        head = next(iter(systems.values()))
        evidence_ids = head.get("evidence_turn_ids") or []
        gold_texts = [texts.get(tid, "") for tid in evidence_ids]
        lines.append(f"## {question_id} · cat {head['category']}")
        lines.append("")
        lines.append(f"**Q**: {head['question']}")
        lines.append("")
        lines.append(f"**Gold**: `{head.get('gold_answer') or '(unanswerable)'}`")
        lines.append("")
        if evidence_ids:
            lines.append("**Gold evidence turns**: " + ", ".join(evidence_ids))
            lines.append("")
        lines.append("| system | verdict | F1 | recall hits | note tokens | answer |")
        lines.append("| --- | --- | --- | --- | --- | --- |")
        for system in ("weftmem", "naive", "nomem"):
            row = systems.get(system)
            if row is None:
                continue
            answer = str(row.get("candidate_answer") or "").replace("|", "\\|")
            lines.append(
                f"| {system} | {row.get('verdict')} | {row.get('f1', 0):.3f} | "
                f"{len(row.get('recall_ids') or [])} | {row.get('note_tokens', 0)} | "
                f"{answer[:180]} |"
            )
        note = _note_text(dump, "weftmem", question_id)
        presence = [_appears(text, note) for text in gold_texts if text]
        row = systems.get("weftmem") or {}
        if row.get("note_tokens", 0) > NOTE_BUDGET_TOKENS:
            capped += 1
        lines.append("")
        lines.append(
            "**Evidence in the memory block**: "
            + ("yes" if any(presence) else "no")
            + f" ({sum(presence)}/{len(presence)})"
            if presence
            else "**Evidence in the memory block**: n/a"
        )
        lines.append("")
        lines.append(f"**Diagnosis**: {_diagnose(row, presence)}")
        lines.append("")

    lines.append("## Caps")
    lines.append("")
    lines.append(
        f"- Questions whose memory block exceeded the {NOTE_BUDGET_TOKENS}-token "
        f"packing budget after rendering: {capped}/{len(by_question)}"
    )
    reported = [r.get("note_tokens", 0) for r in rows if r["system"] == "weftmem"]
    if reported:
        lines.append(
            f"- weftmem memory block tokens: min {min(reported)} / "
            f"max {max(reported)} / mean {sum(reported) / len(reported):.0f}"
        )
    hits = [len(r.get("recall_ids") or []) for r in rows if r["system"] == "weftmem"]
    if hits:
        lines.append(
            f"- weftmem recall hits per question: min {min(hits)} / max {max(hits)}"
        )
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.inspect")
    parser.add_argument("--run", required=True, type=pathlib.Path)
    parser.add_argument("--episodes", required=True, type=pathlib.Path)
    parser.add_argument("--dump", required=True, type=pathlib.Path)
    parser.add_argument("--out", type=pathlib.Path)
    args = parser.parse_args(argv)

    report = build(args.run, args.episodes, args.dump)
    out = args.out or (args.run / "review.md")
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(report, encoding="utf-8", newline="\n")
    sys.stdout.write(f"wrote {out} ({len(report.splitlines())} lines)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
