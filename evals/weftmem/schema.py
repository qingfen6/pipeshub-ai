"""Normalized episode/question formats shared by every eval dataset."""

import uuid

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

# Fixed forever: changing it re-keys every turn/question id and would
# invalidate any stored eval results.
ID_NAMESPACE = uuid.uuid5(uuid.NAMESPACE_URL, "https://weftmem.dev/evals/v1")


def make_id(episode_id: str, scope: str, idx: int) -> str:
    """Deterministic id: same (episode, session-or-"qa", position) -> same id."""
    return str(uuid.uuid5(ID_NAMESPACE, f"{episode_id}:{scope}:{idx}"))


class _EvalModel(BaseModel):
    # forbid: a typo in hand-converted third-party data should fail loudly
    # instead of silently dropping a field.
    model_config = ConfigDict(extra="forbid")


class EvalTurn(_EvalModel):
    turn_id: str
    session_id: str
    speaker: str
    text: str
    # AwareDatetime rejects naive values, so time comparisons never mix zones.
    occurred_at: AwareDatetime
    # Source-native id (LoCoMo "D1:3"); evidence hit-rate is measured on it.
    dia_id: str | None = None
    # Kept apart from `text` so the original utterance is not altered.
    image_caption: str | None = None


class EvalSession(_EvalModel):
    session_id: str
    occurred_at: AwareDatetime
    turns: list[EvalTurn] = Field(default_factory=list)


class EvalEpisode(_EvalModel):
    episode_id: str
    sessions: list[EvalSession] = Field(default_factory=list)

    def dia_to_turn_id(self) -> dict[str, str]:
        """Source dia_id -> turn_id, so raw evidence can be resolved to turns."""
        mapping: dict[str, str] = {}
        for session in self.sessions:
            for turn in session.turns:
                if turn.dia_id is not None:
                    mapping.setdefault(turn.dia_id, turn.turn_id)
        return mapping


class EvalQuestion(_EvalModel):
    question_id: str
    episode_id: str
    question: str
    # Empty for unanswerable (adversarial) questions.
    answer: str
    category: int
    # Raw source form, e.g. "D1:3".
    evidence: list[str] = Field(default_factory=list)
    # `evidence` resolved to turn_ids; unresolvable entries are omitted.
    evidence_turn_ids: list[str] = Field(default_factory=list)
    # LoCoMo category 5 ships a trap answer instead of a real one.
    adversarial_answer: str | None = None
