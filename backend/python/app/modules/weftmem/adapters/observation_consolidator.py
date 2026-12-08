# pyright: reportPrivateUsage=false
"""Consolidation: facts into observations, the way Hindsight does it.

A fact says one thing happened; an observation says what that adds up to --
"Nate has taken his turtles for a walk twice", "Nate lives in Chicago (he lived
in Boston until 2023)". Hindsight builds them in one loop and this is that loop,
`_process_memory_batch` in `engine/consolidation/consolidator.py`, with its
storage swapped for the engine's:

1. for each new fact, recall the observations it may touch (`_find_related_
   observations`: observations only, round-robin fusion with no reranker, 512
   tokens, the facts each rests on shown beneath it);
2. one model call per batch of facts (`_consolidate_batch_with_llm`), whose
   answer `_FactBatchResponse.to_actions` turns into creates, updates, deletes
   and skips -- both vendored, so what the model is asked and how its answer is
   read are upstream's;
3. apply them: a create writes an observation citing its facts, an update closes
   the observation it rewrites and stores the successor (the engine's
   `replace_fact`: where Hindsight rewrites the row and appends to
   `observation_history`, the earlier version stays here as a closed version),
   a delete removes one, and a delete marked as a merge hands its evidence to
   the observation that absorbed it (`_fold_deleted_evidence`);
4. mark the batch consolidated, so the next pass reads only what is new. A batch
   whose call failed is marked nothing and bisected, as upstream does, so one
   bad fact costs itself and not its neighbours.

Not ported, each with its reason: the semantic dedup probe (`_dedup_adjudicate`:
needs an embedding of each observation and a nearest-neighbour read, and is a
second line of defence behind the exact-text guard that is ported), the decision
model triage (a hosted service; it only saves calls), observation scopes and
per-scope limits (our isolation is `Scope`, not tags), the second ask for facts
the answer left unaddressed, and the observation-change history table.
"""

from __future__ import annotations

import asyncio
import json
import logging
import uuid
from collections.abc import Callable
from dataclasses import dataclass, field
from datetime import UTC, datetime, tzinfo
from typing import TYPE_CHECKING, Any, cast
from zoneinfo import ZoneInfo

from app.modules.weftmem.adapters.hindsight_config import HindsightConsolidationConfig
from app.modules.weftmem.engine import estimate_tokens
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    ItemType,
    RecallQuery,
    Scope,
)
from app.modules.weftmem.vendor.hindsight.consolidation.consolidator import (
    _CLOSEST_SHOWN,
    _OUTER_RETRY_INITIAL_BACKOFF,
    _OUTER_RETRY_MAX_BACKOFF,
    _aggregate_source_fields,
    _BatchFailureClass,
    _build_fact_response_model,
    _build_observations_for_llm,  # pyright: ignore[reportUnknownVariableType]
    _call_with_one_reask,
    _classify_batch_failure,
    _ConsolidationBatchResponse,
    _CreateAction,
    _duplicate_create_target,  # pyright: ignore[reportUnknownVariableType]
    _latest_time,
    _merge_max,
    _merge_min,
    _norm_obs_text,
    _prompt_time,
    _UpdateAction,
)
from app.modules.weftmem.vendor.hindsight.consolidation.dedup import (
    DEDUP_PROMPT,
    DEDUP_TOP_K,
    DedupDecision,
    dedup_decision_from_response,
)
from app.modules.weftmem.vendor.hindsight.consolidation.prompts import (
    build_consolidation_input,
    build_consolidation_system_prompt,
)
from app.modules.weftmem.vendor.hindsight.consolidation.triage import fact_sentence
from app.modules.weftmem.vendor.hindsight.source_facts import (
    select_source_facts_within_budget,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.engine import WeftMemEngine
    from app.modules.weftmem.vendor.hindsight.llm_interface import LLMInterface

__all__ = ["ConsolidationReport", "ObservationConsolidator"]


logger = logging.getLogger(__name__)

# Fixed, so the same facts concluding the same sentence give the same id: a pass
# that stopped before marking its facts rewrites the observation it had written
# instead of adding a second one.
_OBSERVATION_NAMESPACE = uuid.UUID("3d7e2a1c-9b4f-5e68-a1c3-7f20d84b6e19")
#: Upstream re-asks unaddressed facts at most twice, then gives a singleton its own call.
_UNADDRESSED_REASKS = 2


@dataclass(slots=True)
class ConsolidationReport:
    """What one pass did, for the log: counts of facts and of writes."""

    facts_read: int = 0
    created: int = 0
    updated: int = 0
    deleted: int = 0
    # Facts left unmarked because the model could not answer for them; the next
    # pass reads them again.
    failed: int = 0


@dataclass(frozen=True, slots=True)
class _View:
    """What `_build_observations_for_llm` reads off a stored memory: upstream's
    `MemoryFact` has these attribute names, ours has other ones."""

    id: str
    text: str
    source_fact_ids: list[str]
    occurred_start: datetime | None
    occurred_end: datetime | None
    mentioned_at: datetime | None


#: Upstream annotates these with its own `MemoryFact`, which is not vendored, so
#: the shape this module relies on is stated once, here.
_ObservationsForLLM = Callable[
    [list[_View], dict[str, _View], datetime | None, tzinfo], list[dict[str, Any]]
]
_DuplicateTarget = Callable[[str, dict[str, _View], set[str]], str | None]
_build_observations: _ObservationsForLLM = cast(
    "_ObservationsForLLM", _build_observations_for_llm
)
_duplicate_target: _DuplicateTarget = cast("_DuplicateTarget", _duplicate_create_target)


def _handled_fact_ids(actions: _ConsolidationBatchResponse) -> set[str]:
    """Facts explicitly consumed by a create/update, or explicitly skipped as chatter."""
    handled = {skip.fact_id for skip in actions.skips}
    for action in (*actions.creates, *actions.updates):
        handled.update(action.source_fact_ids)
    return handled


@dataclass(slots=True)
class _Pool:
    """The observations the batch's facts may touch, as the model is shown them."""

    observations: dict[str, Fact] = field(default_factory=dict[str, Fact])
    # Each fact's best-ranked observations, which its prompt line names.
    closest: dict[str, list[str]] = field(default_factory=dict[str, list[str]])
    source_facts: dict[str, _View] = field(default_factory=dict[str, _View])


class ObservationConsolidator:
    def __init__(
        self,
        engine: WeftMemEngine,
        llm: LLMInterface,
        config: HindsightConsolidationConfig | None = None,
        *,
        now: Callable[[], datetime] = lambda: datetime.now(UTC),
        sleep: Callable[[float], Any] = asyncio.sleep,
    ) -> None:
        super().__init__()
        self._engine = engine
        self._llm = llm
        self._config = config or HindsightConsolidationConfig()
        self._now = now
        # Injectable so a test of the retry ladder does not wait out its backoff.
        self._sleep = sleep
        self._unaddressed_attempts: dict[str, int] = {}

    async def run(self, scope: Scope) -> ConsolidationReport:
        """Read what is new for `scope`, up to one round's worth, and write what
        it adds up to. A recall that fails raises: proceeding without the
        observations a fact may touch would turn an update into a duplicate
        create, so the facts stay unread for the next pass."""
        report = ConsolidationReport()
        pending = await self._engine.pending_consolidation(
            scope, limit=self._config.consolidation_max_memories_per_round
        )
        report.facts_read = len(pending)
        size = max(self._config.consolidation_llm_batch_size, 1)
        for start in range(0, len(pending), size):
            await self._consolidate(scope, pending[start : start + size], report)
        return report

    async def _consolidate(
        self, scope: Scope, batch: Sequence[Fact], report: ConsolidationReport
    ) -> None:
        pool = await self._pool(scope, batch)
        actions = await self._decide(batch, pool)
        if actions is None:
            if len(batch) > 1:
                # Upstream's adaptive bisection: a smaller batch varies the
                # input, which is what an input-shaped failure needs.
                middle = len(batch) // 2
                await self._consolidate(scope, batch[:middle], report)
                await self._consolidate(scope, batch[middle:], report)
            else:
                logger.warning(
                    "weftmem consolidation: fact %s left for the next pass",
                    batch[0].fact_id,
                )
                report.failed += 1
            return
        handled = _handled_fact_ids(actions)
        unaddressed = [fact for fact in batch if fact.fact_id not in handled]
        if unaddressed:
            # Upstream only treats an omission in a batch as an oversight. A
            # singleton omission is the model's own judgement (chatter/no durable
            # knowledge), so it is settled without another paid model call.
            await self._apply(scope, batch, pool, actions, report, mark=handled)
            if len(batch) == 1:
                # Upstream treats a singleton omission as the model's implicit
                # no-durable-knowledge verdict; only omissions from a larger
                # response are considered likely oversights and re-asked.
                await self._engine.mark_consolidated(scope, unaddressed, self._now())
                self._unaddressed_attempts.pop(batch[0].fact_id, None)
                return
            first: list[Fact] = []
            again: list[Fact] = []
            exhausted: list[Fact] = []
            for fact in unaddressed:
                attempts = self._unaddressed_attempts.get(fact.fact_id, 0) + 1
                self._unaddressed_attempts[fact.fact_id] = attempts
                if attempts == 1:
                    first.append(fact)
                elif attempts <= _UNADDRESSED_REASKS:
                    again.append(fact)
                else:
                    exhausted.append(fact)
            if first:
                # First re-ask together; facts omitted again are split to
                # singletons by the next pass, matching upstream's queue.
                await self._consolidate(scope, first, report)
            for fact in again:
                await self._consolidate(scope, [fact], report)
            if exhausted:
                logger.warning(
                    "weftmem consolidation: %d facts still unaddressed after %d re-asks; "
                    "marking them settled",
                    len(exhausted),
                    _UNADDRESSED_REASKS,
                )
                await self._engine.mark_consolidated(scope, exhausted, self._now())
                for fact in exhausted:
                    self._unaddressed_attempts.pop(fact.fact_id, None)
            return
        await self._apply(scope, batch, pool, actions, report, mark=handled)

    # -- step 1: the observations each fact may touch ---------------------------

    async def _pool(self, scope: Scope, batch: Sequence[Fact]) -> _Pool:
        recalls = await asyncio.gather(*(self._related(scope, fact) for fact in batch))
        pool = _Pool()
        ranked: dict[str, list[str]] = {}
        for fact, ids in zip(batch, recalls, strict=True):
            ranked[fact.fact_id] = ids[:_CLOSEST_SHOWN]
        wanted = list(dict.fromkeys(i for ids in recalls for i in ids))
        found = {f.fact_id: f for f in await self._engine.get_facts(scope, wanted)}
        # Kept in recall order; one that vanished since the recall is skipped.
        for observation_id in wanted:
            observation = found.get(observation_id)
            if observation is not None and observation.kind is FactKind.OBSERVATION:
                pool.observations[observation_id] = observation
        pool.closest = {
            fact_id: [i for i in ids if i in pool.observations]
            for fact_id, ids in ranked.items()
        }
        pool.source_facts = await self._source_facts(scope, pool.observations)
        return pool

    async def _related(self, scope: Scope, fact: Fact) -> list[str]:
        result = await self._engine.recall(
            RecallQuery(
                query=fact.text,
                scope=scope,
                depth="low"
                if self._config.consolidation_recall_budget == "low"
                else "mid",
                max_tokens=self._config.consolidation_max_tokens,
                item_types=frozenset({ItemType.OBSERVATION}),
                # Upstream: "both the cross-encoder (semantic #1 -> reranked
                # #37) and RRF (semantic #1 -> outside the 512-token budget)
                # were measured to bury that twin; interleave guarantees each
                # retrieval arm's top hits a slot".
                fusion="interleave",
            )
        )
        return [hit.item_id for hit in result.hits]

    async def _source_facts(
        self, scope: Scope, observations: dict[str, Fact]
    ) -> dict[str, _View]:
        """The facts each observation rests on, within upstream's token budgets
        (`select_source_facts_within_budget`, in observation-rank order)."""
        by_observation = {
            oid: list(o.source_fact_ids) for oid, o in observations.items()
        }
        ordered = list(dict.fromkeys(s for ids in by_observation.values() for s in ids))
        if not ordered:
            return {}
        sources = {f.fact_id: f for f in await self._engine.get_facts(scope, ordered)}
        selection = select_source_facts_within_budget(
            source_ids_ordered=ordered,
            source_fact_ids_by_obs=by_observation,
            text_by_id={sid: f.text for sid, f in sources.items()},
            max_total_tokens=self._config.consolidation_source_facts_max_tokens,
            max_tokens_per_observation=(
                self._config.consolidation_source_facts_max_tokens_per_observation
            ),
            count_tokens=estimate_tokens,
        )
        return {sid: _view(sources[sid]) for sid in selection.ids}

    # -- step 2: one model call for the batch ----------------------------------

    async def _decide(
        self, batch: Sequence[Fact], pool: _Pool
    ) -> _ConsolidationBatchResponse | None:
        """`_consolidate_batch_with_llm`, without its metrics and prompt cache:
        the same prompt, the same ids, the same retry ladder. None means the
        call failed and nothing may be written."""
        tz = ZoneInfo(self._config.default_timezone)
        views = {oid: _view(o) for oid, o in pool.observations.items()}
        obs_time = {
            oid: _latest_time(v.occurred_start, v.occurred_end, v.mentioned_at)
            for oid, v in views.items()
        }
        fact_time = {
            f.fact_id: _latest_time(f.valid_from, f.valid_to, f.mentioned_at)
            for f in batch
        }
        # Oldest first, so a later fact reads as the change it is.
        ordered = sorted(
            batch,
            key=lambda f: fact_time[f.fact_id] or datetime.min.replace(tzinfo=UTC),
        )
        newest_fact = max((t for t in fact_time.values() if t), default=None)
        # F1.. and O1..: the answer quotes an id in every entry, and a uuid is
        # ~20 tokens against 2. Mapped back right after the call.
        alias = {f.fact_id: f"F{i}" for i, f in enumerate(ordered, 1)}
        alias.update({oid: f"O{i}" for i, oid in enumerate(views, 1)})
        real_id = {short: real for real, short in alias.items()}

        def short(real: str) -> str:
            return alias.get(real, real)

        observations_text = "[]"
        if views:
            newest_input = _latest_time(
                *(t for f in batch for t in (f.valid_from, f.valid_to, f.mentioned_at))
            )
            listed = _build_observations(
                list(views.values()), pool.source_facts, newest_input, tz
            )
            for entry in listed:
                entry["id"] = short(str(entry["id"]))
            observations_text = (
                "[\n" + ",\n".join(_json(entry) for entry in listed) + "\n]"
            )

        def fact_line(fact: Fact) -> str:
            line = f"[{short(fact.fact_id)}] {fact.text}"
            times = [
                f"{key}={shown}"
                for key, shown in (
                    ("occurred_start", _prompt_time(fact.valid_from, tz)),
                    ("occurred_end", _prompt_time(fact.valid_to, tz)),
                    ("mentioned_at", _prompt_time(fact.mentioned_at, tz)),
                )
                if shown
            ]
            if times:
                line += f" ({', '.join(times)})"
            if ids := pool.closest.get(fact.fact_id):
                # The time comparison per pair, done here: models compare dates
                # badly.
                moment = fact_time[fact.fact_id]
                named = [
                    f"{short(oid)} (stated after this fact)"
                    if moment and (t := obs_time.get(oid)) and t > moment
                    else short(oid)
                    for oid in ids
                ]
                line += f"\n  closest existing observations: {', '.join(named)}"
            return line

        system_prompt = build_consolidation_system_prompt(
            llm_output_language=self._config.llm_output_language
        )
        user_content = build_consolidation_input(
            facts_text="\n".join(fact_line(f) for f in ordered),
            observations_text=observations_text,
            observations_mission=self._config.observations_mission,
            observation_capacity_note=None,
            timezone_name=self._config.default_timezone,
        )
        response_model = _build_fact_response_model([short(f.fact_id) for f in ordered])
        call_kwargs: dict[str, Any] = {
            "messages": [
                {"role": "system", "content": system_prompt},
                {"role": "user", "content": user_content},
            ],
            "response_format": response_model,
            "temperature": self._config.llm_temperature_consolidation,
            "scope": "consolidation",
        }
        for attempt in range(1, self._config.consolidation_max_attempts + 1):
            try:
                answer = await _call_with_one_reask(
                    self._llm, call_kwargs, response_model
                )
                return answer.with_real_ids(real_id).to_actions(
                    {oid: v.text for oid, v in views.items()},
                    {
                        f.fact_id: f"{t:%Y-%m-%d %H:%M}: {fact_sentence({'text': f.text})}"
                        if (t := fact_time[f.fact_id])
                        else fact_sentence({"text": f.text})
                        for f in ordered
                    },
                    lambda fid, oid: bool(
                        (ft := fact_time.get(fid))
                        and (ot := obs_time.get(oid))
                        and ot > ft
                    ),
                    # What the prompt marked: a fact's closest observations,
                    # and those newer than every fact.
                    lambda fid, oid: (
                        oid in pool.closest.get(fid, ())
                        or bool(
                            newest_fact
                            and (ot := obs_time.get(oid))
                            and ot > newest_fact
                        )
                    ),
                )
            except Exception as exc:
                failure = _classify_batch_failure(exc)
                if failure is _BatchFailureClass.PROPAGATE:
                    raise
                if failure is _BatchFailureClass.FAIL_FAST:
                    # An identical re-send cannot help; bisecting can.
                    logger.warning("weftmem consolidation call failed: %r", exc)
                    return None
                logger.warning(
                    "weftmem consolidation call failed (attempt %d/%d): %r",
                    attempt,
                    self._config.consolidation_max_attempts,
                    exc,
                )
                if attempt < self._config.consolidation_max_attempts:
                    await self._sleep(
                        min(
                            _OUTER_RETRY_INITIAL_BACKOFF * (2 ** (attempt - 1)),
                            _OUTER_RETRY_MAX_BACKOFF,
                        )
                    )
        return None

    # -- step 3: the writes -------------------------------------------------------

    async def _apply(
        self,
        scope: Scope,
        batch: Sequence[Fact],
        pool: _Pool,
        actions: _ConsolidationBatchResponse,
        report: ConsolidationReport,
        *,
        mark: set[str] | None = None,
    ) -> None:
        by_id = {f.fact_id: f for f in batch}
        # An observation closed by an update is replaced by a successor with a
        # new id; later steps of the same response must find the current one.
        current: dict[str, str] = {oid: oid for oid in pool.observations}

        # A response can both update and delete one observation (a fact that
        # supersedes it: the model rewrites it and also deletes "the old one").
        # The update carries the newer knowledge, so it wins.
        updated_ids = {u.observation_id for u in actions.updates}
        merged_away: list[tuple[Fact, str | None]] = []
        for delete in actions.deletes:
            gone = pool.observations.get(delete.observation_id)
            if delete.observation_id in updated_ids or gone is None:
                continue
            target = delete.merged_into
            if target == delete.observation_id or target not in pool.observations:
                target = None
            if delete.merged_into:
                merged_away.append((gone, target))
            deleted = await self._engine.delete_facts(scope, [delete.observation_id])
            report.deleted += len(deleted)

        for update in actions.updates:
            if await self._update(scope, update, by_id, pool, current):
                report.updated += 1

        shown = {_norm_obs_text(o.text): _view(o) for o in pool.observations.values()}
        update_texts = {_norm_obs_text(u.text) for u in actions.updates if u.text}
        for create in actions.creates:
            if await self._create(scope, create, by_id, shown, update_texts, report):
                report.created += 1

        # After the response's own updates, so the survivor is extended as
        # rewritten.
        for gone, target in merged_away:
            await self._fold(scope, gone, target, current)

        # The response consumed these facts, whatever it did with them: marked in
        # the same pass as the observations that carry them, so a fact is read
        # once.
        marked = [fact for fact in batch if mark is None or fact.fact_id in mark]
        if marked:
            await self._engine.mark_consolidated(scope, marked, self._now())
        for fact in marked:
            self._unaddressed_attempts.pop(fact.fact_id, None)

    async def _update(
        self,
        scope: Scope,
        update: _UpdateAction,
        by_id: dict[str, Fact],
        pool: _Pool,
        current: dict[str, str],
    ) -> bool:
        if not update.text.strip():
            logger.warning("weftmem consolidation: discarded an update with no text")
            return False
        old = pool.observations.get(update.observation_id)
        sources = [by_id[i] for i in update.source_fact_ids if i in by_id]
        if old is None or not sources:
            # The observation must be one the model was shown, and the update
            # must cite facts of this batch.
            logger.warning(
                "weftmem consolidation: rejected an update of %s", update.observation_id
            )
            return False
        successor = self._observation(
            scope,
            text=update.text,
            sources=sources,
            earlier=old,
        )
        if successor.fact_id == old.fact_id:
            # The same sentence over the same facts: nothing to write.
            return False
        await self._engine.replace_fact(scope, old.fact_id, successor)
        current[old.fact_id] = successor.fact_id
        return True

    async def _create(
        self,
        scope: Scope,
        create: _CreateAction,
        by_id: dict[str, Fact],
        shown: dict[str, _View],
        update_texts: set[str],
        report: ConsolidationReport,
    ) -> bool:
        if not create.text.strip():
            logger.warning("weftmem consolidation: discarded a create with no text")
            return False
        sources = [by_id[i] for i in create.source_fact_ids if i in by_id]
        if not sources:
            logger.warning("weftmem consolidation: a create cites no fact of the batch")
            return False
        # Exact text is already an unambiguous duplicate and costs no extra call.
        twin = _duplicate_target(create.text, shown, update_texts)
        if twin is not None:
            logger.info(
                "weftmem consolidation: exact duplicate create matched %s", twin
            )
            return False
        nearest = await self._semantic_observation(create.text, scope)
        if nearest is not None:
            observation, decision = nearest
            if decision["action"] == "merge":
                successor = self._observation(
                    scope,
                    text=decision["text"] or observation.text,
                    sources=sources,
                    earlier=observation,
                )
                if successor.fact_id != observation.fact_id:
                    await self._engine.replace_fact(
                        scope, observation.fact_id, successor
                    )
                    report.updated += 1
                return False
        _ = await self._engine.write_facts(
            [self._observation(scope, text=create.text, sources=sources)]
        )
        return True

    async def _semantic_observation(
        self, text: str, scope: Scope
    ) -> tuple[Fact, dict[str, str]] | None:
        """Probe the closest stored observations, then ask upstream's focused
        merge-or-keep question for a candidate at the semantic threshold.
        Search/model failures fail open to a normal create."""
        if self._config.consolidation_dedup_threshold >= 1.0:
            return None
        if not 0.0 <= self._config.consolidation_dedup_threshold <= 1.0:
            logger.warning(
                "weftmem semantic dedup threshold is outside [0, 1]; skipping"
            )
            return None
        dense = self._engine._channels.get(Channel.DENSE)
        if dense is None:
            return None
        try:
            ranked = await dense.search(
                scope,
                text,
                limit=min(self._config.consolidation_dedup_top_k, DEDUP_TOP_K),
                item_types=frozenset({ItemType.OBSERVATION}),
            )
        except Exception as exc:
            logger.warning("weftmem semantic dedup probe skipped: %r", exc)
            return None
        qualified = [
            hit
            for hit in ranked
            if hit.score >= self._config.consolidation_dedup_threshold
        ]
        if not qualified:
            return None
        candidates = await self._engine.get_facts(
            scope, [hit.item_id for hit in qualified]
        )
        by_id = {fact.fact_id: fact for fact in candidates}
        for hit in qualified:
            observation = by_id.get(hit.item_id)
            if observation is None:
                continue
            try:
                response = await self._llm.call(
                    messages=[
                        {
                            "role": "user",
                            "content": DEDUP_PROMPT.format(
                                new=text, existing=observation.text
                            ),
                        }
                    ],
                    response_format=DedupDecision,
                    temperature=self._config.llm_temperature_consolidation,
                    scope="consolidation_dedup",
                )
                decision = dedup_decision_from_response(response.content)
                return observation, {
                    "action": decision.action,
                    "text": decision.text.strip(),
                }
            except Exception as exc:
                logger.warning("weftmem semantic dedup adjudication skipped: %r", exc)
                return None
        return None

    async def _fold(
        self,
        scope: Scope,
        gone: Fact,
        target_id: str | None,
        current: dict[str, str],
    ) -> None:
        """`_fold_deleted_evidence`: move a merged-away observation's evidence
        onto the observation that absorbed it. Without a usable target the
        evidence is queued again and the next pass attaches it."""
        evidence = await self._engine.get_facts(scope, list(gone.source_fact_ids))
        if not evidence:
            return
        survivors = (
            await self._engine.get_facts(scope, [current[target_id]])
            if target_id is not None
            else []
        )
        if survivors and survivors[0].kind is FactKind.OBSERVATION:
            survivor = survivors[0]
            folded = self._observation(
                scope,
                text=survivor.text,
                sources=evidence,
                earlier=survivor,
                bounds_from=gone,
            )
            if folded.fact_id != survivor.fact_id:
                await self._engine.replace_fact(scope, survivor.fact_id, folded)
                current[target_id] = folded.fact_id  # type: ignore[index]
            return
        await self._engine.mark_consolidated(scope, evidence, None)

    def _observation(
        self,
        scope: Scope,
        *,
        text: str,
        sources: Sequence[Fact],
        earlier: Fact | None = None,
        bounds_from: Fact | None = None,
    ) -> Fact:
        """An observation over `sources`; with `earlier`, the successor that
        also carries what the observation it replaces rested on, and whose time
        bounds widen, never narrow, as upstream's `_TemporalBounds` does."""
        aggregate = _aggregate_source_fields(
            [
                {
                    "occurred_start": f.valid_from,
                    "occurred_end": f.valid_to,
                    "mentioned_at": f.mentioned_at,
                }
                for f in sources
            ],
            tags=[],
        )
        start, end, mentioned = (
            aggregate.occurred_start,
            aggregate.occurred_end,
            aggregate.mentioned_at,
        )
        for carried in (earlier, bounds_from):
            if carried is not None:
                start = _merge_min(start, carried.valid_from)
                end = _merge_max(end, carried.valid_to)
                mentioned = _merge_max(mentioned, carried.mentioned_at)
        cited = tuple(
            dict.fromkeys(
                [
                    *(earlier.source_fact_ids if earlier is not None else ()),
                    *(f.fact_id for f in sources),
                ]
            )
        )
        turns = tuple(
            dict.fromkeys(
                [
                    *(earlier.source_turn_ids if earlier is not None else ()),
                    *(t for f in sources for t in f.source_turn_ids),
                ]
            )
        )
        # The first spelling met is the earliest one.
        spelled: dict[str, str] = {}
        for entity in (
            *(earlier.entities if earlier is not None else ()),
            *(e for f in sources for e in f.entities),
        ):
            if entity.strip():
                _ = spelled.setdefault(entity.strip().casefold(), entity.strip())
        owner = f"{scope.org_id}/{scope.user_id}/{scope.agent_id}"
        return Fact(
            fact_id=str(
                uuid.uuid5(
                    _OBSERVATION_NAMESPACE,
                    f"{owner}/{'|'.join(sorted(cited))}/{_norm_obs_text(text)}",
                )
            ),
            scope=scope,
            kind=FactKind.OBSERVATION,
            text=text.strip(),
            entities=tuple(spelled.values()),
            valid_from=start,
            valid_to=end,
            mentioned_at=mentioned,
            created_at=self._now(),
            source_turn_ids=turns,
            source_fact_ids=cited,
            # An observation is never itself read again.
            consolidated_at=self._now(),
        )


def _view(fact: Fact) -> _View:
    return _View(
        id=fact.fact_id,
        text=fact.text,
        source_fact_ids=list(fact.source_fact_ids),
        occurred_start=fact.valid_from,
        occurred_end=fact.valid_to,
        mentioned_at=fact.mentioned_at,
    )


def _json(entry: dict[str, Any]) -> str:
    # One observation per line, no indentation: the pool is nearly all of a
    # batch's uncached input (`_consolidate_batch_with_llm`).
    return json.dumps(entry, ensure_ascii=False)
