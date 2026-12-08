"""WeftMem data model: the records the memory engine stores and returns.

Two clocks run through every record. Event time (`valid_from`/`valid_to`,
`occurred_at`) is when something was true or said in the world; transaction
time (`created_at`/`expired_at`) is when this system learned or retired it.
Recall "as of" a moment reads event time; audit reads transaction time.
Nothing is ever overwritten: a changed fact gets a new version and the old
one is closed (`superseded_by`, `valid_to`), so the history stays queryable.
"""

from __future__ import annotations

from collections.abc import (  # noqa: TC003 - pydantic resolves it at runtime
    Collection,
    Iterable,
    Mapping,
    Sequence,
)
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
    "RebuildReport",
    "RecallResult",
    "RetainItem",
    "Role",
    "Scope",
    "dedupe_hits",
    "entity_expansion",
    "entity_key",
    "is_unconsolidated",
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
    # What consolidation concluded from several facts (Hindsight's
    # "observation"): a pattern, a count, the current state of something that
    # changed. It cites the facts it rests on in `source_fact_ids`.
    OBSERVATION = "observation"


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
    # Where the fact came from, as Hindsight's retain keeps it: the content item
    # (`RetainItem.document_id`) and the chunk of it the fact was read from
    # (0-based within that item). Replacing a document replaces its facts.
    document_id: str | None = None
    chunk_index: int | None = Field(default=None, ge=0)
    # When the content that yielded this fact happened (Hindsight's
    # `mentioned_at`); `valid_from`/`valid_to` are when the fact itself held.
    mentioned_at: datetime | None = None
    # Facts this one is caused by: Hindsight's backward-looking `caused_by`
    # relation, resolved from the extractor's batch ordinals to fact ids.
    caused_by: tuple[str, ...] = ()
    # The facts an observation was consolidated from; empty for a fact. Its
    # length is the observation's proof count.
    source_fact_ids: tuple[str, ...] = ()
    # When consolidation last read this fact; None means it has not yet.
    consolidated_at: datetime | None = None

    _aware = field_validator(
        "valid_from",
        "valid_to",
        "created_at",
        "expired_at",
        "mentioned_at",
        "consolidated_at",
    )(_require_aware)

    @model_validator(mode="after")
    def _check_versions(self) -> Fact:
        if self.status is FactStatus.SUPERSEDED and self.superseded_by is None:
            raise ValueError("a superseded fact must name its successor")
        if self.valid_from and self.valid_to and self.valid_to < self.valid_from:
            raise ValueError("valid_to precedes valid_from")
        if self.kind is FactKind.OBSERVATION and not self.source_fact_ids:
            raise ValueError("an observation must cite the facts it rests on")
        return self

    @property
    def item_type(self) -> ItemType:
        """How this record is indexed and recalled: an observation is searched
        apart from the facts it was drawn from."""
        return (
            ItemType.OBSERVATION if self.kind is FactKind.OBSERVATION else ItemType.FACT
        )

    @property
    def proof_count(self) -> int:
        return len(self.source_fact_ids) or 1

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


class RetainItem(BaseModel):
    """One piece of content to remember: what Hindsight calls a `RetainContent`.

    The unit of retention is a content item, not a conversation: a chat
    exchange, a document section and a LoCoMo session are all items, and only
    the caller knows how to cut its source into them. Field names follow
    upstream's (`RetainContent` in `retain/types.py`, plus the `document_id`
    its retain API takes beside it) so an upstream capability maps one to one.
    `source_turn_ids` is the one addition: upstream keeps the original text in
    its chunk tables, we keep it as verbatim `Turn`s and need the link.
    """

    model_config = ConfigDict(frozen=True)

    content: str = Field(min_length=1)
    # Retaining the same document again replaces what it produced before.
    document_id: str = Field(min_length=1)
    source_turn_ids: tuple[str, ...] = Field(min_length=1)
    # What the content is (a conversation between two people, a document title);
    # the extractor reads it, so it is the place to say who is speaking.
    context: str = ""
    # When the content happened, which is what relative dates in it are read
    # against. None means "now".
    event_date: datetime | None = None
    metadata: Mapping[str, str] = Field(default_factory=dict[str, str])
    # Text that surrounds this item without being part of it (the message a
    # reply answers); shown to the extractor read-only.
    context_before: str = ""
    context_after: str = ""

    _aware = field_validator("event_date")(_require_aware)


class ItemType(StrEnum):
    FACT = "fact"
    TURN = "turn"
    OBSERVATION = "observation"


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
    #: Recall boost per channel, as one of Hindsight's levels ("low", "medium",
    #: "high"). A boosted channel's ranks are divided before their RRF
    #: contribution, so its hits survive the cut when the pool is larger than the
    #: candidate cap without overriding another channel's vote; a pool within
    #: the cap is not reordered (see `fusion.rrf`). Empty means plain fusion.
    channel_boosts: Mapping[Channel, str] = Field(default_factory=dict[Channel, str])
    #: How the channels' rankings are merged: ``rrf`` (reciprocal-rank fusion,
    #: and the reranker if one is configured) or ``interleave`` (round-robin,
    #: no reranker). Upstream recalls with ``interleave`` when the question is
    #: "is there already an observation about this", because RRF averages a hit
    #: that is first in one channel and absent from the rest down below the
    #: budget.
    fusion: Literal["rrf", "interleave"] = "rrf"
    # Apply Hindsight's CE × recency × temporal × proof-count formula when
    # rerank scores are available; off preserves CE-only order.
    combined_scoring: bool = False
    #: Drop the facts an observation in the result already rests on, and give
    #: their room to the next-best results.
    prefer_observations: bool = False
    #: Hindsight's `include_chunks`: also return the verbatim turns the hits
    #: were read from, apart from the hits and on a budget of their own, so
    #: the sentence an answer needs is not lost to the fact that summarised it.
    include_source_turns: bool = False
    #: Tokens for those turns: upstream's `DEFAULT_RECALL_CHUNKS_MAX_TOKENS`.
    max_source_turn_tokens: int = Field(default=1_000, ge=0)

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
    # Optional raw cross-encoder score and its [0, 1] relevance normalization.
    # None when reranking is off or its provider supplies no score.
    rerank_score: float | None = None
    rerank_normalized: float | None = None
    combined_score: float | None = None
    occurred_at: datetime | None = None
    # Who said it, so a rendered note can tell the user's words from the
    # assistant's; the same text means different things from each.
    speaker: str | None = None
    status: FactStatus | None = None
    source_turn_ids: tuple[str, ...] = ()
    # Older versions of a fact, oldest first, when the query asked for them.
    history: tuple[Fact, ...] = ()
    # For an observation: the facts it was consolidated from.
    source_fact_ids: tuple[str, ...] = ()
    tokens: int = Field(ge=0)


def entity_key(name: str) -> str:
    """What two spellings of one entity share: whitespace collapsed, case
    folded. Hindsight's registry matches on ``LOWER(canonical_name)`` after the
    same whitespace intake."""
    return " ".join(name.split()).casefold()


def entity_expansion(
    facts: Iterable[Fact], entity_keys: Collection[str], per_entity_limit: int
) -> list[Fact]:
    """The rule `MemoryStore.facts_by_entities` states, over facts the caller
    has already filtered to what the reader may see: current ones that
    mention one of the keys, newest first, each entity capped, each fact once."""
    wanted = set(entity_keys)
    newest_first = sorted(
        (f for f in facts if f.status in (FactStatus.ACTIVE, FactStatus.CONFLICTED)),
        key=lambda f: (f.valid_from or f.created_at, f.fact_id),
        reverse=True,
    )
    taken: dict[str, int] = {}
    chosen: dict[str, Fact] = {}
    for fact in newest_first:
        for key in {entity_key(e) for e in fact.entities} & wanted:
            if taken.get(key, 0) >= per_entity_limit:
                continue
            taken[key] = taken.get(key, 0) + 1
            chosen[fact.fact_id] = fact
    return list(chosen.values())


def is_unconsolidated(fact: Fact) -> bool:
    """Whether consolidation still has to read `fact`: an active fact that is
    not itself an observation and has not been read yet."""
    return (
        fact.kind is not FactKind.OBSERVATION
        and fact.status is FactStatus.ACTIVE
        and fact.consolidated_at is None
    )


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
    # The turns the hits were read from, when the query asked for them; a
    # turn that is already a hit is not repeated here, and `tokens_used`
    # does not count them.
    source_turns: tuple[RecallHit, ...] = ()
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
    """Durable retain work for turns already stored.

    The job is deliberately small: the turns are the source of truth, while the
    job records enough metadata to replay extraction after a process restart.
    """

    model_config = ConfigDict(frozen=True)

    job_id: str = Field(min_length=1)
    scope: Scope
    turn_ids: tuple[str, ...] = Field(min_length=1)
    document_id: str = Field(min_length=1)
    mode: Literal["user", "exchange"] = "user"
    status: Literal["queued", "running", "completed", "failed"] = "queued"
    attempts: int = Field(default=0, ge=0)
    error: str | None = None
    created_at: datetime
    updated_at: datetime

    _aware = field_validator("created_at", "updated_at")(_require_aware)


class RebuildReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    turns_indexed: int = Field(ge=0)
    facts_indexed: int = Field(ge=0)


class ForgetReport(BaseModel):
    model_config = ConfigDict(frozen=True)

    turns_deleted: int = Field(ge=0)
    facts_deleted: int = Field(ge=0)
