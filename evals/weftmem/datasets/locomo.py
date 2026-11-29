"""Parse the LoCoMo10 release into WeftMem eval episodes and questions."""

import ast
import re
from datetime import UTC, datetime
from typing import Any

from evals.weftmem.schema import (
    EvalEpisode,
    EvalQuestion,
    EvalSession,
    EvalTurn,
    make_id,
)

_SESSION_KEY = re.compile(r"session_(\d+)")
_DIA_ID = re.compile(r"D\d+:\d+")
# The release writes the same turn both ways (`D30:5` in the turn list,
# `D30:05` in a question's evidence), so both must resolve to one id.
_LEADING_ZERO = re.compile(r"^(D\d+):0+(\d+)$")
# e.g. "1:56 pm on 8 May, 2023". The source has no zone, so every timestamp is
# stamped UTC; only the relative order of sessions matters for the evals.
_DATE_FORMAT = "%I:%M %p on %d %B, %Y"
KNOWN_CATEGORIES = frozenset(range(1, 6))


def parse_date(value: str) -> datetime:
    """Parse a LoCoMo session timestamp into a UTC-aware datetime."""
    return datetime.strptime(value.strip(), _DATE_FORMAT).replace(tzinfo=UTC)


def parse_evidence(raw: object) -> tuple[list[str], list[str]]:
    """Return (dia_ids, problems); never raises on malformed evidence."""
    problems: list[str] = []
    items: list[object]
    if isinstance(raw, str):
        try:
            parsed = ast.literal_eval(raw)
        except (ValueError, SyntaxError):
            # A bare "D1:3" or "D1:3 D2:4" is not a Python literal but is
            # still recoverable, so salvage ids instead of losing the signal.
            parsed = [raw]
        items = list(parsed) if isinstance(parsed, (list, tuple)) else [parsed]
    elif isinstance(raw, (list, tuple)):
        items = list(raw)
    else:
        return [], [f"evidence has unsupported type {type(raw).__name__}"]

    ids: list[str] = []
    for item in items:
        text = item if isinstance(item, str) else ""
        if _DIA_ID.fullmatch(text):
            found = [text]
        else:
            found = _DIA_ID.findall(text)
            if found:
                problems.append(f"evidence {item!r} normalized to {found}")
            else:
                problems.append(f"evidence {item!r} has no valid D<n>:<m> id")
        found = [_strip_leading_zero(dia) for dia in found]
        ids.extend(i for i in found if i not in ids)
    return ids, problems


def _strip_leading_zero(dia_id: str) -> str:
    """`D30:05` and `D30:5` name the same turn."""
    return _LEADING_ZERO.sub(r"\1:\2", dia_id)


def _parse_session(
    episode_id: str,
    key: str,
    turns_raw: object,
    date_raw: object,
    warnings: list[str],
) -> EvalSession | None:
    where = f"{episode_id} {key}"
    if not isinstance(date_raw, str):
        warnings.append(f"{where}: missing {key}_date_time, session skipped")
        return None
    try:
        occurred_at = parse_date(date_raw)
    except ValueError:
        warnings.append(f"{where}: unparseable date {date_raw!r}, session skipped")
        return None
    if not isinstance(turns_raw, list):
        warnings.append(f"{where}: turns is not a list, session skipped")
        return None

    turns: list[EvalTurn] = []
    for idx, turn in enumerate(turns_raw):
        if not isinstance(turn, dict) or "speaker" not in turn:
            warnings.append(f"{where}[{idx}]: malformed turn skipped")
            continue
        text = turn.get("text")
        if not isinstance(text, str):
            warnings.append(f"{where}[{idx}]: missing text, using empty string")
            text = ""
        turns.append(
            EvalTurn(
                # idx is the position in the source list (not in `turns`), so
                # ids stay stable even when a neighbour is skipped.
                turn_id=make_id(episode_id, key, idx),
                session_id=key,
                speaker=str(turn["speaker"]),
                text=text,
                occurred_at=occurred_at,
                dia_id=turn.get("dia_id"),
                image_caption=turn.get("blip_caption"),
            )
        )
    return EvalSession(session_id=key, occurred_at=occurred_at, turns=turns)


def _parse_episode(
    episode_id: str, conversation: dict[str, Any], warnings: list[str]
) -> EvalEpisode:
    numbered = []
    for key in conversation:
        match = _SESSION_KEY.fullmatch(key)
        if match:
            numbered.append((int(match.group(1)), key))
    sessions: list[EvalSession] = []
    # Numeric sort: lexicographic order would put session_10 before session_2.
    for _, key in sorted(numbered):
        session = _parse_session(
            episode_id,
            key,
            conversation[key],
            conversation.get(f"{key}_date_time"),
            warnings,
        )
        if session is not None:
            sessions.append(session)
    return EvalEpisode(episode_id=episode_id, sessions=sessions)


def _parse_questions(
    episode: EvalEpisode, qa: list[dict[str, Any]], warnings: list[str]
) -> list[EvalQuestion]:
    dia_to_turn = episode.dia_to_turn_id()
    questions: list[EvalQuestion] = []
    for idx, item in enumerate(qa):
        where = f"{episode.episode_id} qa[{idx}]"
        try:
            category = int(item["category"])
        except (KeyError, TypeError, ValueError):
            warnings.append(f"{where}: bad category {item.get('category')!r}, skipped")
            continue
        if category not in KNOWN_CATEGORIES:
            warnings.append(f"{where}: unknown category {category}, kept as-is")
        if not isinstance(item.get("question"), str):
            warnings.append(f"{where}: missing question text, skipped")
            continue

        evidence, problems = parse_evidence(item.get("evidence", []))
        warnings.extend(f"{where}: {p}" for p in problems)
        resolved = []
        for dia_id in evidence:
            if dia_id in dia_to_turn:
                resolved.append(dia_to_turn[dia_id])
            else:
                warnings.append(f"{where}: evidence {dia_id} matches no turn")

        answer = item.get("answer")
        adversarial = item.get("adversarial_answer")
        questions.append(
            EvalQuestion(
                question_id=make_id(episode.episode_id, "qa", idx),
                episode_id=episode.episode_id,
                question=item["question"],
                answer="" if answer is None else str(answer),
                category=category,
                evidence=evidence,
                evidence_turn_ids=resolved,
                adversarial_answer=None if adversarial is None else str(adversarial),
            )
        )
    return questions


def parse_locomo(
    raw: list[dict[str, Any]], warnings: list[str] | None = None
) -> tuple[list[EvalEpisode], list[EvalQuestion]]:
    """Normalize LoCoMo records; problems are appended to `warnings` if given.

    The return shape is fixed by the dataset-layer contract, so warnings travel
    through an optional out-parameter instead of the return value.
    """
    sink = warnings if warnings is not None else []
    episodes: list[EvalEpisode] = []
    questions: list[EvalQuestion] = []
    for pos, record in enumerate(raw):
        episode_id = record.get("sample_id")
        if not isinstance(episode_id, str) or not episode_id:
            episode_id = f"locomo-{pos}"
            sink.append(f"record {pos}: no sample_id, using {episode_id!r}")
        episode = _parse_episode(episode_id, record.get("conversation", {}), sink)
        episodes.append(episode)
        questions.extend(_parse_questions(episode, record.get("qa", []), sink))
    return episodes, questions
