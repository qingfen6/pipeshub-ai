import json
from pathlib import Path

import pytest

from evals.weftmem import import_cli
from evals.weftmem.datasets.locomo import parse_evidence, parse_locomo
from evals.weftmem.schema import EvalEpisode, EvalQuestion


def _turn(dia_id: str, speaker: str = "Ann", text: str = "hi") -> dict:
    return {"speaker": speaker, "dia_id": dia_id, "text": text}


def _raw() -> list[dict]:
    # session_10 is listed before session_2 and session_9 on purpose.
    conversation = {
        "speaker_a": "Ann",
        "speaker_b": "Bob",
        "session_10_date_time": "9:05 am on 3 June, 2023",
        "session_10": [_turn("D10:1")],
        "session_2_date_time": "1:56 pm on 8 May, 2023",
        "session_2": [_turn("D2:1"), {**_turn("D2:2", "Bob"), "blip_caption": "a cat"}],
        "session_9_date_time": "11:30 am on 20 May, 2023",
        "session_9": [_turn("D9:1")],
    }
    qa = [
        {
            "question": "q1",
            "answer": "a1",
            "evidence": ["D2:1"],
            "category": "1",
        },
        {
            "question": "q2",
            "answer": 2023,
            "evidence": "['D2:2', 'D9:1']",
            "category": 2,
        },
        {
            "question": "q3",
            "adversarial_answer": "trap",
            "evidence": [],
            "category": 5,
        },
    ]
    return [{"sample_id": "conv-x", "conversation": conversation, "qa": qa}]


def test_sessions_sorted_numerically() -> None:
    episodes, _ = parse_locomo(_raw())
    ids = [s.session_id for s in episodes[0].sessions]
    assert ids == ["session_2", "session_9", "session_10"]


def test_time_is_aware_and_comparable() -> None:
    episodes, _ = parse_locomo(_raw())
    times = [s.occurred_at for s in episodes[0].sessions]
    assert all(
        t.tzinfo is not None and t.utcoffset().total_seconds() == 0 for t in times
    )
    assert times == sorted(times)
    assert times[0].hour == 13 and times[0].minute == 56
    assert times[0].day == 8 and times[0].month == 5
    turn = episodes[0].sessions[0].turns[0]
    assert turn.occurred_at == times[0]


def test_ids_are_deterministic_and_unique() -> None:
    ep1, q1 = parse_locomo(_raw())
    ep2, q2 = parse_locomo(_raw())
    turns1 = [t.turn_id for s in ep1[0].sessions for t in s.turns]
    turns2 = [t.turn_id for s in ep2[0].sessions for t in s.turns]
    assert turns1 == turns2
    assert [q.question_id for q in q1] == [q.question_id for q in q2]
    assert len(set(turns1)) == len(turns1)
    assert not set(turns1) & {q.question_id for q in q1}


def test_evidence_resolves_to_turns() -> None:
    episodes, questions = parse_locomo(_raw())
    mapping = episodes[0].dia_to_turn_id()
    assert set(mapping) == {"D2:1", "D2:2", "D9:1", "D10:1"}
    assert questions[1].evidence == ["D2:2", "D9:1"]
    assert questions[1].evidence_turn_ids == [mapping["D2:2"], mapping["D9:1"]]
    assert questions[1].answer == "2023"
    assert questions[2].answer == "" and questions[2].adversarial_answer == "trap"
    assert questions[0].category == 1


def test_evidence_parse_success() -> None:
    assert parse_evidence("['D1:3', 'D2:7']") == (["D1:3", "D2:7"], [])
    assert parse_evidence(["D1:3"]) == (["D1:3"], [])


@pytest.mark.parametrize(
    ("raw", "ids"),
    [
        ("D9:1 D4:4", ["D9:1", "D4:4"]),
        (["D8:6; D9:17"], ["D8:6", "D9:17"]),
        (["D"], []),
        ("not python [", []),
        (42, []),
    ],
)
def test_evidence_parse_failure_does_not_raise(raw: object, ids: list[str]) -> None:
    got, problems = parse_evidence(raw)
    assert got == ids
    assert problems


def test_bad_inputs_become_warnings() -> None:
    raw = _raw()
    raw[0]["qa"][0]["evidence"] = ["D", "D99:1"]
    raw[0]["qa"].append({"question": "q4", "answer": "x", "category": 9})
    raw[0]["qa"].append({"question": "q5", "answer": "x", "category": "zzz"})
    raw[0]["conversation"]["session_3"] = [_turn("D3:1")]
    warnings: list[str] = []
    episodes, questions = parse_locomo(raw, warnings)
    text = "\n".join(warnings)
    assert "no valid D<n>:<m> id" in text
    assert "D99:1 matches no turn" in text
    assert "unknown category 9" in text
    assert "bad category 'zzz'" in text
    assert "session_3: missing session_3_date_time" in text
    assert [s.session_id for s in episodes[0].sessions] == [
        "session_2",
        "session_9",
        "session_10",
    ]
    # unknown category is kept, unparseable one is dropped
    assert [q.category for q in questions] == [1, 2, 5, 9]


def test_jsonl_passthrough_roundtrip(tmp_path: Path) -> None:
    episodes, questions = parse_locomo(_raw())
    src = tmp_path / "mine.jsonl"
    lines = [e.model_dump_json() for e in episodes]
    lines += [
        json.dumps({"kind": "question", **q.model_dump(mode="json")}) for q in questions
    ]
    src.write_text("\n".join(lines) + "\n", encoding="utf-8")

    out = tmp_path / "out" / "episodes.jsonl"
    code = import_cli.main(["--format", "jsonl", "--path", str(src), "--out", str(out)])
    assert code == 0

    q_out = import_cli.questions_path_for(out)
    back_eps = [
        EvalEpisode.model_validate_json(line)
        for line in out.read_text(encoding="utf-8").splitlines()
    ]
    back_qs = [
        EvalQuestion.model_validate_json(line)
        for line in q_out.read_text(encoding="utf-8").splitlines()
    ]
    assert back_eps == episodes
    assert back_qs == questions


def test_jsonl_bad_rows_are_skipped_with_warning(tmp_path: Path) -> None:
    src = tmp_path / "bad.jsonl"
    src.write_text('{"episode_id": "e", "oops": 1}\nnot json\n', encoding="utf-8")
    warnings: list[str] = []
    eps, qs = import_cli.load_jsonl(src, warnings)
    assert eps == [] and qs == []
    assert len(warnings) == 2


def test_cli_locomo_filters_and_stats(
    tmp_path: Path, capsys: pytest.CaptureFixture[str]
) -> None:
    raw = [*_raw(), {**_raw()[0], "sample_id": "conv-y"}]
    src = tmp_path / "locomo.json"
    src.write_text(json.dumps(raw), encoding="utf-8")
    out = tmp_path / "episodes.jsonl"
    import_cli.main(
        [
            "--format",
            "locomo",
            "--path",
            str(src),
            "--out",
            str(out),
            "--episode-id",
            "conv-y",
        ]
    )
    summary = capsys.readouterr().out.strip()
    assert summary == "episodes=1 sessions=3 turns=4 questions=3 warnings=0"
    assert all(
        json.loads(line)["episode_id"] == "conv-y"
        for line in import_cli.questions_path_for(out).read_text("utf-8").splitlines()
    )
