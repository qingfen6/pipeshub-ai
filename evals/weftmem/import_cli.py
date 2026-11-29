"""Import third-party datasets into WeftMem episode/question JSONL files.

Run: python -m evals.weftmem.import_cli --format locomo --path ... --out ...
"""

import argparse
import json
import sys
from pathlib import Path

from pydantic import ValidationError

from evals.weftmem.datasets.locomo import parse_locomo
from evals.weftmem.schema import EvalEpisode, EvalQuestion

FORMATS = ("locomo", "jsonl")


def questions_path_for(out: Path) -> Path:
    """Sibling file for questions: episodes.jsonl -> episodes.questions.jsonl."""
    return out.with_name(f"{out.stem}.questions{out.suffix}")


def _select_raw_locomo(
    raw: object, episode_id: str | None, limit: int | None
) -> list[dict[str, object]]:
    """Keep only the requested LoCoMo records, before parsing.

    Narrowing the raw records rather than the parsed episodes keeps the warning
    count attached to the episodes the run actually uses.
    """
    if not isinstance(raw, list):
        return []
    records = [item for item in raw if isinstance(item, dict)]
    if episode_id is not None:
        records = [r for r in records if r.get("sample_id") == episode_id]
    if limit is not None:
        records = records[: max(limit, 0)]
    return records


def load_jsonl(
    path: Path, warnings: list[str]
) -> tuple[list[EvalEpisode], list[EvalQuestion]]:
    """Validate rows that are already in our schema and pass them through.

    A row is a question if it has `question_id`, an episode if it has
    `sessions`; an optional `kind` ("episode"/"question") overrides that.
    """
    episodes: list[EvalEpisode] = []
    questions: list[EvalQuestion] = []
    with path.open(encoding="utf-8") as handle:
        for lineno, line in enumerate(handle, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
                if not isinstance(row, dict):
                    raise ValueError("row is not a JSON object")
                kind = row.pop("kind", None)
                if kind is None:
                    kind = "question" if "question_id" in row else "episode"
                if kind == "episode":
                    episodes.append(EvalEpisode.model_validate(row))
                elif kind == "question":
                    questions.append(EvalQuestion.model_validate(row))
                else:
                    raise ValueError(f"unknown kind {kind!r}")
            except (ValueError, ValidationError) as exc:
                # Skip-and-count instead of abort so one bad row in a large
                # hand-converted file doesn't hide the rest.
                first = str(exc).splitlines()[0]
                warnings.append(f"{path.name}:{lineno}: {first}")
    return episodes, questions


def select(
    episodes: list[EvalEpisode],
    questions: list[EvalQuestion],
    episode_id: str | None,
    limit: int | None,
) -> tuple[list[EvalEpisode], list[EvalQuestion]]:
    if episode_id is not None:
        episodes = [e for e in episodes if e.episode_id == episode_id]
    if limit is not None:
        episodes = episodes[:limit]
    # Questions follow their episodes so an exported pair is always consistent.
    kept = {e.episode_id for e in episodes}
    return episodes, [q for q in questions if q.episode_id in kept]


def write_jsonl(path: Path, rows: list[EvalEpisode] | list[EvalQuestion]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8", newline="\n") as handle:
        for row in rows:
            handle.write(row.model_dump_json() + "\n")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="python -m evals.weftmem.import_cli")
    parser.add_argument("--format", required=True, choices=FORMATS)
    parser.add_argument("--path", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path, help="episodes JSONL")
    parser.add_argument(
        "--questions-out",
        type=Path,
        help="questions JSONL (default: <out stem>.questions.jsonl)",
    )
    parser.add_argument("--episode-id", help="keep only this episode")
    parser.add_argument("--limit", type=int, help="keep the first N episodes")
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    warnings: list[str] = []

    if args.format == "locomo":
        # A missing or malformed dataset is a wrong invocation, not a crash to
        # debug through a traceback: say which file and exit with a code.
        try:
            with args.path.open(encoding="utf-8") as handle:
                raw = json.load(handle)
        except (OSError, json.JSONDecodeError) as exc:
            sys.stderr.write(f"cannot read {args.path}: {exc}\n")
            return 2
        # Narrow the raw records before parsing, so the reported warnings belong
        # to the episodes actually kept rather than to the whole file.
        raw = _select_raw_locomo(raw, args.episode_id, args.limit)
        episodes, questions = parse_locomo(raw, warnings)
    else:
        try:
            episodes, questions = load_jsonl(args.path, warnings)
        except OSError as exc:
            # Same reason as above: a missing input names the file.
            sys.stderr.write(f"cannot read {args.path}: {exc}\n")
            return 2

    episodes, questions = select(episodes, questions, args.episode_id, args.limit)
    questions_out = args.questions_out or questions_path_for(args.out)
    try:
        write_jsonl(args.out, episodes)
        write_jsonl(questions_out, questions)
    except OSError as exc:
        # A bad --out path should name the file, not dump a traceback.
        sys.stderr.write(f"cannot write {args.out}: {exc}\n")
        return 2

    for message in warnings:
        sys.stderr.write(f"warning: {message}\n")
    sessions = [s for e in episodes for s in e.sessions]
    sys.stdout.write(
        f"episodes={len(episodes)} sessions={len(sessions)} "
        f"turns={sum(len(s.turns) for s in sessions)} "
        f"questions={len(questions)} warnings={len(warnings)}\n"
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
