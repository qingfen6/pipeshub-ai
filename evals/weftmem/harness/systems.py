"""The three systems under test, behind one interface.

`weftmem` is the product engine with the product's note rendering and token
budget. `naive` is single-turn lexical top-k with no fusion and no facts.
`nomem` sends the question alone. They share `prompts.answer_messages`, so
the only difference that reaches the model is the memory block.
"""

from __future__ import annotations

import time
from dataclasses import dataclass, field, replace
from typing import TYPE_CHECKING, Protocol

from app.agents.agent_loop.weftmem_wiring import MEMORY_NOTE_MAX_TOKENS, render_note
from app.modules.weftmem.engine import WeftMemEngine, estimate_tokens
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex, tokenize
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Channel, ItemType, RecallQuery, Role, Scope, Turn
from app.modules.weftmem.ports import IndexedItem

from evals.weftmem.harness.llm import DEFAULT_ANSWER_MODEL
from evals.weftmem.harness.prompts import answer_messages

if TYPE_CHECKING:
    from collections.abc import Sequence

    from evals.weftmem.harness.llm import ChatClient
    from evals.weftmem.schema import EvalEpisode, EvalQuestion, EvalTurn

__all__ = [
    "NAIVE_TOP_K",
    "AnswerResult",
    "NaiveSystem",
    "NoMemSystem",
    "System",
    "WeftMemSystem",
    "build_systems",
    "eval_scope",
]

#: Turns of raw dialogue. The cap below then trims the block to the same token
#: budget `render_note` is packed under, so naive never gets a larger window.
NAIVE_TOP_K = 8

_STORE_KINDS = ("memory", "neo4j")
_INDEX_KINDS = ("lexical", "qdrant")


@dataclass(frozen=True)
class AnswerResult:
    answer_text: str
    #: Ids the system recalled, in rank order. Empty for nomem.
    recall_ids: tuple[str, ...]
    #: Recalled turns that are gold evidence for this question.
    evidence_turns: tuple[str, ...]
    prompt_tokens: int
    completion_tokens: int
    latency_ms: float
    #: The exact request sent, so a test can check where the memory sits.
    messages: tuple[dict[str, str], ...] = field(default_factory=tuple)
    #: Answer model the request went to, for the prompt dump.
    model: str = ""
    #: Size of the injected memory block, 0 when none was injected. Tells a
    #: reader whether the 1500-token cap cut the recall short.
    note_tokens: int = 0
    memory_chars: int = 0


class System(Protocol):
    name: str

    async def ingest(self, episode: EvalEpisode) -> None: ...

    async def answer(self, question: EvalQuestion) -> AnswerResult: ...


def eval_scope(episode_id: str) -> Scope:
    """One scope per episode, so episodes can never retrieve each other."""
    return Scope(org_id="eval-org", user_id=f"eval-{episode_id}")


def _to_turn(turn: EvalTurn, scope: Scope) -> Turn:
    return Turn(
        turn_id=turn.turn_id,
        scope=scope,
        conversation_id=turn.session_id,
        # LoCoMo turns are two people talking; both are users of the memory.
        role=Role.USER,
        speaker=turn.speaker,
        text=turn.text,
        occurred_at=turn.occurred_at,
        source_ref=turn.dia_id,
    )


class _Answering:
    """Shared model call. Latency covers recall and generation together,
    because that is what a user would wait."""

    def __init__(self, client: ChatClient, model: str) -> None:
        self._client = client
        self._model = model

    async def complete(
        self, question: str, memory_block: str | None, recalled: Sequence[str]
    ) -> AnswerResult:
        messages = answer_messages(question, memory_block)
        started = time.perf_counter()
        text, usage = await self._client.chat(messages, self._model, temperature=0)
        elapsed = (time.perf_counter() - started) * 1000
        return AnswerResult(
            answer_text=text.strip(),
            recall_ids=tuple(recalled),
            evidence_turns=(),
            prompt_tokens=usage.prompt_tokens,
            completion_tokens=usage.completion_tokens,
            latency_ms=elapsed,
            messages=tuple(messages),
            model=self._model,
            # Same estimator the engine packs with, so this number is
            # comparable with the 1500-token budget.
            note_tokens=estimate_tokens(memory_block) if memory_block else 0,
            memory_chars=len(memory_block) if memory_block else 0,
        )


class WeftMemSystem:
    """The product engine. `memory`/`lexical` runs in-process; `neo4j` and
    `qdrant` use the production adapters and are only reachable when those
    services are configured, which the dry run never needs."""

    name = "weftmem"

    def __init__(
        self,
        client: ChatClient,
        *,
        store: str = "memory",
        index: str = "lexical",
        model: str = DEFAULT_ANSWER_MODEL,
        recall_tokens: int | None = None,
        recall_hits: int | None = None,
    ) -> None:
        if store not in _STORE_KINDS:
            raise ValueError(f"store must be one of {_STORE_KINDS}, got {store!r}")
        if index not in _INDEX_KINDS:
            raise ValueError(f"index must be one of {_INDEX_KINDS}, got {index!r}")
        self._store_kind = store
        self._index_kind = index
        # Experiment-only overrides: unset reproduces the product's own budget,
        # so a sweep changes one variable and nothing else.
        self._recall_tokens = recall_tokens
        self._recall_hits = recall_hits
        self._answering = _Answering(client, model)
        self._engine: WeftMemEngine | None = None
        self._scope: Scope | None = None

    async def ingest(self, episode: EvalEpisode) -> None:
        self._scope = eval_scope(episode.episode_id)
        self._engine = await self._build_engine()
        # One call per session: write_turns rejects a batch that mixes scopes,
        # and a session is the unit the product writes in.
        for session in episode.sessions:
            turns = [_to_turn(turn, self._scope) for turn in session.turns]
            if turns:
                _ = await self._engine.write_turns(turns)

    async def answer(self, question: EvalQuestion) -> AnswerResult:
        engine, scope = self._require_ready()
        result = await engine.recall(
            RecallQuery(
                query=question.question,
                scope=scope,
                max_tokens=(
                    self._recall_tokens
                    if self._recall_tokens is not None
                    else MEMORY_NOTE_MAX_TOKENS
                ),
                max_hits=self._recall_hits,
            )
        )
        recalled = tuple(hit.item_id for hit in result.hits)
        produced = await self._answering.complete(
            question.question, render_note(result), recalled
        )
        return _with_evidence(produced, question)

    def _require_ready(self) -> tuple[WeftMemEngine, Scope]:
        if self._engine is None or self._scope is None:
            raise RuntimeError("weftmem.answer called before ingest")
        return self._engine, self._scope

    async def _build_engine(self) -> WeftMemEngine:
        if self._store_kind == "memory" and self._index_kind == "lexical":
            return WeftMemEngine(
                InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
            )
        # The real adapters need a configured AgentContext (ConfigurationService,
        # a live Neo4j/Qdrant) that this harness never builds; importing them
        # here would only cost startup time for a path that cannot succeed.
        raise RuntimeError(
            f"store={self._store_kind!r} index={self._index_kind!r} need a "
            "configured AgentContext; run with --store memory --index lexical "
            "unless those services are wired for this process"
        )


class NaiveSystem:
    """Top-k turns by the product's lexical score, rendered as raw dialogue.

    No fusion and no fact extraction: the point of the baseline is to show
    what the engine adds over plain retrieval of the same text."""

    name = "naive"

    def __init__(
        self,
        client: ChatClient,
        *,
        model: str = DEFAULT_ANSWER_MODEL,
        top_k: int = NAIVE_TOP_K,
    ) -> None:
        self._answering = _Answering(client, model)
        self._top_k = top_k
        self._index = InMemoryLexicalIndex()
        self._turns: dict[str, EvalTurn] = {}
        self._scope: Scope | None = None

    async def ingest(self, episode: EvalEpisode) -> None:
        self._scope = eval_scope(episode.episode_id)
        items: list[IndexedItem] = []
        for session in episode.sessions:
            for turn in session.turns:
                self._turns[turn.turn_id] = turn
                items.append(
                    IndexedItem(
                        item_type=ItemType.TURN,
                        item_id=turn.turn_id,
                        scope=self._scope,
                        text=turn.text,
                        occurred_at=turn.occurred_at,
                    )
                )
        if items:
            await self._index.upsert(items)

    async def answer(self, question: EvalQuestion) -> AnswerResult:
        if self._scope is None:
            raise RuntimeError("naive.answer called before ingest")
        hits = await self._index.search(
            self._scope,
            question.question,
            limit=self._top_k,
            item_types=frozenset({ItemType.TURN}),
        )
        recalled = tuple(hit.item_id for hit in hits)
        block = _render_naive(recalled, self._turns)
        produced = await self._answering.complete(question.question, block, recalled)
        return _with_evidence(produced, question)


class NoMemSystem:
    """The question alone. Recall is always empty, so its evidence hit rate
    stays zero and is not comparable with the other two."""

    name = "nomem"

    def __init__(self, client: ChatClient, *, model: str = DEFAULT_ANSWER_MODEL) -> None:
        self._answering = _Answering(client, model)

    async def ingest(self, episode: EvalEpisode) -> None:
        return None

    async def answer(self, question: EvalQuestion) -> AnswerResult:
        produced = await self._answering.complete(question.question, None, ())
        return _with_evidence(produced, question)


def _render_naive(turn_ids: Sequence[str], turns: dict[str, EvalTurn]) -> str | None:
    """Speaker and time per turn, cut to the product's memory budget.

    Token accounting uses the engine's own estimator so the budget means the
    same thing here as in `render_note`."""
    lines: list[str] = []
    used = 0
    for turn_id in turn_ids:
        turn = turns.get(turn_id)
        if turn is None:
            continue
        when = turn.occurred_at.date().isoformat()
        line = f"- ({when}, {turn.speaker}) {turn.text}"
        cost = estimate_tokens(line)
        if lines and used + cost > MEMORY_NOTE_MAX_TOKENS:
            break
        lines.append(line)
        used += cost
    if not lines:
        return None
    return "Earlier turns:\n" + "\n".join(lines)


def _with_evidence(result: AnswerResult, question: EvalQuestion) -> AnswerResult:
    gold = set(question.evidence_turn_ids)
    # replace(), not a field-by-field rebuild: a rebuilt copy silently drops
    # any field added to AnswerResult later.
    return replace(
        result, evidence_turns=tuple(i for i in result.recall_ids if i in gold)
    )


def _unused_tokenize_guard() -> None:
    # tokenize is re-exported nowhere, but naive ranking must keep using the
    # product tokenizer; referencing it pins that dependency for readers.
    _ = tokenize


def build_systems(
    names: Sequence[str],
    client: ChatClient,
    *,
    store: str = "memory",
    index: str = "lexical",
    model: str = DEFAULT_ANSWER_MODEL,
    recall_tokens: int | None = None,
    recall_hits: int | None = None,
    retrieval_k: int = 8,
    chunk_turns: int = 0,
    keep_collections: bool = False,
) -> list[System]:
    systems: list[System] = []
    for name in names:
        if name == "weftmem":
            systems.append(
                WeftMemSystem(
                    client,
                    store=store,
                    index=index,
                    model=model,
                    recall_tokens=recall_tokens,
                    recall_hits=recall_hits,
                )
            )
        elif name == "naive":
            systems.append(NaiveSystem(client, model=model))
        elif name == "nomem":
            systems.append(NoMemSystem(client, model=model))
        elif name == "pipeshub":
            # Imported here so an offline run never needs the host's services.
            from evals.weftmem.harness.pipeshub_native import PipesHubNativeSystem

            systems.append(
                PipesHubNativeSystem(
                    client,
                    model=model,
                    retrieval_k=retrieval_k,
                    chunk_turns=chunk_turns,
                    keep_collections=keep_collections,
                )
            )
        else:
            raise ValueError(f"unknown system {name!r}")
    return systems
