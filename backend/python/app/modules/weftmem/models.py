"""WeftMem data model: the records the memory engine stores and returns.

Two clocks run through every record. Event time (`valid_from`/`valid_to`,
`occurred_at`) is when something was true or said in the world; transaction
time (`created_at`/`expired_at`) is when this system learned or retired it.
Recall "as of" a moment reads event time; audit reads transaction time.
Nothing is ever overwritten: a changed fact gets a new version and the old
one is closed (`superseded_by`, `valid_to`), so the history stays queryable.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence  # noqa: TC003 - pydantic resolves it at runtime
from datetime import datetime  # noqa: TC003 - pydantic resolves it at runtime
from enum import StrEnum
from types import MappingProxyType
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

__all__ = [
    "CANDIDATES_PER_CHANNEL",
    "Channel",
    "Depth",
    "Fact",
    "FactKind",
    "FactStatus",
    "ForgetReport",
    "IngestJob",
    "ItemType",
    "RecallHit",
    "RecallQuery",
    "RecallResult",
    "Role",
    "Scope",
    "dedupe_hits",
    "Turn",
    "WriteAck",
    "scope_owns",
    "scope_visible",
]


def _require_aware(value: datetime | None) -> datetime | None:
    # Naive datetimes compare wrongly against aware ones and silently shift
    # by the server's local offset; refuse them at the boundary.
    if value is not None and value.utcoffset() is None:
        raise ValueError("datetime must be timezone-aware")
    return value


class Scope(BaseModel):
    """Whose memory this is. `org_id` and `user_id` are mandatory: an unscoped
    read or write is a bug, never a wildcard.

    `agent_id=None` marks memory shared by every agent of the user (the
    default for chat). A record written with an `agent_id` is private to that
    agent; see `scope_visible` for the read rule.
    """

    model_config = ConfigDict(frozen=True)

    org_id: str = Field(min_length=1)
    user_id: str = Field(min_length=1)
    agent_id: str | None = None


def scope_visible(stored: Scope, reader: Scope) -> bool:
    """The single read rule every store and index must apply inside its query
    (never as a post-filter): same org, same user, and the record is either
    shared or private to the reading agent."""
    return (
        stored.org_id == reader.org_id
        and stored.user_id == reader.user_id
        and (stored.agent_id is None or stored.agent_id == reader.agent_id)
    )


def scope_owns(owner: Scope, stored: Scope) -> bool:
    """The delete rule, deliberately narrower than reading: an agent may read
    the user's shared memory but must not erase it. A user-level scope
    (`agent_id=None`) owns everything of that user, so forgetting a user also
    removes every agent's private memory of them."""
    return (
        stored.org_id == owner.org_id
        and stored.user_id == owner.user_id
        and (owner.agent_id is None or stored.agent_id == owner.agent_id)
    )


class Role(StrEnum):
    USER = "user"
    ASSISTANT = "assistant"


class Turn(BaseModel):
    """One utterance, stored verbatim. The only record written synchronously."""

    model_config = ConfigDict(frozen=True)

    turn_id: str = Field(min_length=1)
    scope: Scope
    conversation_id: str = Field(min_length=1)
    role: Role
    # Who spoke, as a display name. Fact kind is decided from this, not from
    # grammatical person in the text.
    speaker: str = Field(min_length=1)
    text: str
    occurred_at: datetime
    # Pointer back to the host's own copy (e.g. a PipesHub message id).
    source_ref: str | None = None

    _aware = field_validator("occurred_at")(_require_aware)


class FactKind(StrEnum):
    # Something about the world or the user, stated by anyone.
    WORLD = "world"
    # Something the assistant itself did or concluded.
    EXPERIENCE = "experience"


class FactStatus(StrEnum):
    ACTIVE = "active"
    SUPERSEDED = "superseded"
    # Contradicts another active fact and no rule could pick a winner; both
    # stay visible, flagged, until a later turn or a person resolves it.
    CONFLICTED = "conflicted"
    RETRACTED = "retracted"


class Fact(BaseModel):
    """A self-contained narrative sentence extracted from one or more turns."""

    model_config = ConfigDict(frozen=True)

    fact_id: str = Field(min_length=1)
    scope: Scope
    kind: FactKind
    text: str = Field(min_length=1)
    speaker: str | None = None
    # Auxiliary keys for conflict candidates; the narrative `text` is what is
    # indexed and shown.
    subject: str | None = None
    predicate: str | None = None
    object: str | None = None
    entities: tuple[str, ...] = ()
    valid_from: datetime | None = None
    valid_to: datetime | None = None
    created_at: datetime
    expired_at: datetime | None = None
    status: FactStatus = FactStatus.ACTIVE
    superseded_by: str | None = None
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    importance: float = Field(default=0.5, ge=0.0, le=1.0)
    episode_id: str | None = None
    source_turn_ids: tuple[str, ...] = Field(min_length=1)
    # Text that reads like a command aimed at the assistant is kept as data
    # but flagged, so the injection layer can quote it defensively.
    suspicious: bool = False

    _aware = field_validator("valid_from", "valid_to", "created_at", "expired_at")(
        _require_aware
    )

    @model_validator(mode="after")
    def _check_versions(self) -> Fact:
        if self.status is FactStatus.SUPERSEDED and self.superseded_by is None:
            raise ValueError("a superseded fact must name its successor")
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ValueError("valid_to precedes valid_from")
        return self

    def current_at(self, as_of: datetime | None) -> bool:
        """Whether recall should rank this version. `as_of=None` means now:
        active and conflicted facts only. A past moment reads event time, so a
        since-superseded fact that was true then is current then."""
        if self.status is FactStatus.RETRACTED:
            return False
        if as_of is None:
            return self.status in (FactStatus.ACTIVE, FactStatus.CONFLICTED)
        if self.valid_from is not None and as_of < self.valid_from:
            return False
        return self.valid_to is None or as_of < self.valid_to


class ItemType(StrEnum):
    FACT = "fact"
    TURN = "turn"


class Channel(StrEnum):
    LEXICAL = "lexical"
    DENSE = "dense"
    STRUCTURAL = "structural"
    TEMPORAL = "temporal"
    SUMMARY = "summary"


Depth = Literal["low", "mid", "high"]

# Candidates each channel contributes before fusion. Independent of the token
# budget: depth trades latency for recall, max_tokens bounds what is returned.
CANDIDATES_PER_CHANNEL: Mapping[str, int] = MappingProxyType(
    {"low": 100, "mid": 300, "high": 1000}
)


class RecallQuery(BaseModel):
    model_config = ConfigDict(frozen=True)

    query: str
    scope: Scope
    depth: Depth = "mid"
    max_tokens: int = Field(default=4096, gt=0)
    #: Optional ceiling on how many items come back, on top of `max_tokens`.
    #: The budget bounds the window; this bounds dilution and gives a reranker
    #: a short list to work with.
    max_hits: int | None = Field(default=None, gt=0)
    item_types: frozenset[ItemType] = frozenset(ItemType)
    as_of: datetime | None = None
    include_history: bool = False
    #: Per-channel weight in fusion (1.0 is neutral). A boosted channel's ranks
    #: are divided before their RRF contribution, so it wins ties without being
    #: able to override another channel's vote. Empty means plain fusion.
    channel_boosts: Mapping[Channel, float] = Field(default_factory=dict[Channel, float])

    _aware = field_validator("as_of")(_require_aware)


class RecallHit(BaseModel):
    model_config = ConfigDict(frozen=True)

    item_type: ItemType
    item_id: str
    text: str
    # Fused score (RRF, then boosts); comparable only within one result.
    score: float
    # 1-based rank per channel that returned the item; absent = not found by it.
    ranks: Mapping[Channel, int] = Field(default_factory=lambda: MappingProxyType({}))
    occurred_at: datetime | None = None
    # Who said it, so a rendered note can tell the user's words from the
    # assistant's; the same text means different things from each.
    speaker: str | None = None
    status: FactStatus | None = None
    source_turn_ids: tuple[str, ...] = ()
    # Older versions of a fact, oldest first, when the query asked for them.
    history: tuple[Fact, ...] = ()
    tokens: int = Field(ge=0)


def dedupe_hits(hits: Sequence[RecallHit]) -> list[RecallHit]:
    """Drop repeated items, keeping the first (best-ranked) occurrence.

    Fusion already folds one item coming from several channels, but a caller
    that also appends conversation context can hand the same turn in twice —
    and a duplicate is not harmless: it spends the note's token budget on a
    repeat of words that are already there, which is exactly the budget the
    next, unseen hit needed. (`item_type`, `item_id`) is the identity, because
    a turn id and a fact id may be the same string.
    """
    seen: set[tuple[ItemType, str]] = set()
    unique: list[RecallHit] = []
    for hit in hits:
        key = (hit.item_type, hit.item_id)
        if key in seen:
            continue
        seen.add(key)
        unique.append(hit)
    return unique


class RecallResult(BaseModel):
    model_config = ConfigDict(frozen=True)

    hits: tuple[RecallHit, ...]
    tokens_used: int = Field(ge=0)
    # Nothing relevant enough was found: the caller should say it does not
    # know rather than answer from weak hits.
    evidence_insufficient: bool
    # How many candidates each channel produced before fusion (diagnostics).
    candidates: Mapping[Channel, int] = Field(
        default_factory=lambda: MappingProxyType({})
    )


class WriteAck(BaseModel):
    model_config = ConfigDict(frozen=True)

    turn_ids: tuple[str, ...]
    # Facts carry their own ids; a turn write leaves this empty.
    fact_ids: tuple[str, ...] = ()
    job_id: str | None = None


class IngestJob(BaseModel):
    """Background work for turns already stored: index, embed, extract."""

    model_config = ConfigDict(frozen=True)

    job_id: str = Field(min_length=1)
    scope: Scope
    turn_ids: tuple[str, ...] = Field(min_length=1)


class ForgetReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    turns_deleted: int = Field(ge=0)
    facts_deleted: int = Field(ge=0)
