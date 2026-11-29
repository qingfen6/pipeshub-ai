"""How much of the conversation did each system actually put in the prompt?

A score comparison is only meaningful at comparable coverage: retrieving eight
whole sessions is close to "give the model the transcript", while eight isolated
turns is not. Both render one line per turn as ``- (date, speaker) text``, so the
same counter works for every system's dump.

Usage:
    python -m evals.weftmem.coverage --dump <dump dir> --episodes <episodes jsonl>
"""

from __future__ import annotations

import argparse
import json
import pathlib
import re
import statistics
import sys
from typing import Any

# One rendered turn per line; the note is a single multi-line string, so the
# anchor must be per line rather than per string.
_TURN_LINE = re.compile(r"^-\s\((\d{4}-\d{2}-\d{2}),\s", re.MULTILINE)


def _read_jsonl(path: pathlib.Path) -> list[dict[str, Any]]:
    try:
        raw = path.read_text(encoding="utf-8")
    except OSError as exc:
        sys.exit(f"cannot read {path}: {exc}")
    rows: list[dict[str, Any]] = []
    for line in raw.splitlines():
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError:
                continue
    return rows


def _episode_turns(path: pathlib.Path) -> tuple[dict[str, int], str]:
    """episode_id -> number of turns, and the id of the first episode."""
    counts: dict[str, int] = {}
    first = ""
    for episode in _read_jsonl(path):
        episode_id = str(episode.get("episode_id", ""))
        turns = sum(len(s.get("turns", [])) for s in episode.get("sessions", []))
        counts[episode_id] = turns
        first = first or episode_id
    return counts, first


def _dump_stats(path: pathlib.Path) -> tuple[int, int, int]:
    """(turn lines, note tokens, passages) for one dumped request."""
    try:
        doc = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return 0, 0, 0
    lines = 0
    passages = 0
    for message in doc.get("messages", []):
        content = str(message.get("content", ""))
        lines += len(_TURN_LINE.findall(content))
        passages += content.count("---") if "---" in content else 0
    return lines, int(doc.get("note_tokens") or 0), passages


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.coverage")
    parser.add_argument("--dump", required=True, type=pathlib.Path)
    parser.add_argument("--episodes", required=True, type=pathlib.Path)
    args = parser.parse_args(argv)

    per_episode, first = _episode_turns(args.episodes)
    total_turns = per_episode.get(first, 0)
    if total_turns == 0:
        sys.exit(f"no turns found in {args.episodes}")

    header = f"{'system':10} {'题数':>4} {'turns/题':>9} {'覆盖率':>8} {'tokens/题':>10}"
    sys.stdout.write(header + "\n")
    for system_dir in sorted(p for p in args.dump.iterdir() if p.is_dir()):
        files = sorted(system_dir.glob("*.json"))
        if not files:
            continue
        stats = [_dump_stats(path) for path in files]
        lines = statistics.mean(item[0] for item in stats)
        tokens = statistics.mean(item[1] for item in stats)
        sys.stdout.write(
            f"{system_dir.name:10} {len(files):>4} {lines:>9.1f} "
            f"{lines / total_turns:>7.0%} {tokens:>10.0f}\n"
        )
    sys.stdout.write(f"\n(episode {first}: {total_turns} turns in total)\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
