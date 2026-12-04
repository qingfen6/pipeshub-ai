"""SUBSET of Hindsight's consolidation engine (MIT): the pure decision code only.

Upstream ``engine/consolidation/consolidator.py`` (4,353 lines at commit
c828c7e) is the job that reads unconsolidated rows from PostgreSQL, calls the
LLM, and writes observations back in one transaction. Nearly all of it is that
persistence and scheduling (asyncpg, ``get_memories``, ``fq_table``,
``db_utils``, metrics, the worker stage). WeftMem owns its own stores, so none
of it is copied.

What is copied, verbatim and in upstream order, is the part that decides
things from data already in memory:

* the answer schema (``_FactBatchResponse`` and its entries) and
  ``to_actions``, which turns one answer per new fact into creates, updates
  and deletes: repeated statements are cited as evidence of one observation;
* the helpers those need (earlier-state notes, time formatting, temporal
  aggregation over source facts);
* ``_call_with_one_reask``, the one place that re-asks the model with the
  schema errors.

Not copied because they need the database, the metrics collector or a
provider SDK: ``_consolidate_batch_with_llm`` (it mixes prompt assembly with
metrics and the retry ladder, so the caller in
``weftmem/adapters/observation_consolidator.py`` assembles the prompt from
``prompts.py`` itself), the dedup/fold/apply/delete paths, scope-limit and
strategy parsing, and recall of existing observations. The helpers that the
adapter's prompt assembly and retry ladder need are appended at the end of this
file (see the NOTICE, "Observation pass").

Its imports differ from upstream; each change is listed in the NOTICE at the
vendor root.
"""

import json
import logging
import re
from collections.abc import Callable
from dataclasses import dataclass
from datetime import datetime, timezone, tzinfo
from enum import StrEnum
from typing import Any

from pydantic import (
    AliasChoices,
    BaseModel,
    ConfigDict,
    Field,
    ValidationError,
    field_validator,
)

from app.modules.weftmem.adapters.hindsight_llm import (
    reask_messages,
    sanitize_llm_output,
)

from ..llm_interface import OutputTooLongError, ProviderRateLimitResetError
from ..stored_dates import finite_utc

logger = logging.getLogger(__name__)


def _unique_source_ids(v: str | list[str]) -> list[str]:
    """Drop repeated ids, keeping order. A looping model can repeat one id thousands of
    times, and every copy would be stored and re-sent to the next prompt (#4799)."""
    if isinstance(v, str):
        return [v]
    return list(dict.fromkeys(v))


def _advertise_required(*fields: str) -> Callable[[dict[str, Any]], None]:
    """A ``json_schema_extra`` that lists ``fields`` as required while validation keeps their
    defaults. A grammar-constrained model skips optional fields: flash-lite left most update
    reasons empty (#5938). A provider that ignores the hint, or a response without them, still
    validates."""

    def extra(schema: dict[str, Any]) -> None:
        schema["required"] = list(dict.fromkeys([*schema.get("required", []), *fields]))

    return extra


class _CreateAction(BaseModel):
    """A new observation, built from an answer entry by :meth:`_FactBatchResponse.to_actions`."""

    text: str
    source_fact_ids: list[str]  # memory UUIDs of the new facts behind it
    # What the entry said the fact is about. Diagnostic only — surfaced in the consolidation
    # trace to explain duplicate creates.
    reason: str = ""

    @field_validator("text", mode="before")
    @classmethod
    def sanitize_text(cls, v: str) -> str:
        return sanitize_llm_output(v) or ""

    @field_validator("source_fact_ids", mode="before")
    @classmethod
    def ensure_list(cls, v: str | list[str]) -> list[str]:
        return _unique_source_ids(v)


class _UpdateAction(BaseModel):
    """A rewrite of an existing observation, built by :meth:`_FactBatchResponse.to_actions`."""

    observation_id: str  # UUID of the existing observation to update
    reason: str = ""  # the verdict that produced it (diagnostic only)
    text: str
    source_fact_ids: list[str]  # memory UUIDs of the new facts behind it

    @field_validator("text", mode="before")
    @classmethod
    def sanitize_text(cls, v: str) -> str:
        return sanitize_llm_output(v) or ""

    @field_validator("source_fact_ids", mode="before")
    @classmethod
    def ensure_list(cls, v: str | list[str]) -> list[str]:
        return _unique_source_ids(v)


class _DeleteAction(BaseModel):
    """One DELETE from an LLM response.

    ``observation_id`` stays required — a delete naming no target has no defensible
    fallback, and guessing one would remove the wrong observation. But rejecting the
    entry rejects the ENTIRE ``_FactBatchResponse``, taking the batch's
    perfectly good creates and updates with it (#4152), so a near-miss is worth
    absorbing rather than paying a bisected re-run for: models that copy the
    observation's own field name emit ``id``, which is unambiguous here because a
    delete entry has exactly one identifier. ``populate_by_name`` keeps the
    canonical name working for in-process construction, and the generated JSON
    schema still advertises ``observation_id`` alone (pydantic emits the first
    of the ``AliasChoices``), so what a grammar-constrained provider is told to
    emit does not change — this only widens what a free-form one gets away with.
    """

    model_config = ConfigDict(populate_by_name=True)

    observation_id: str = Field(validation_alias=AliasChoices("observation_id", "id"))
    # The observation that now carries this one's content, when the delete merges it into
    # another: its evidence moves there. A delete without it retires a belief.
    merged_into: str | None = None
    reason: str = ""  # LLM's one-sentence justification (diagnostic only)


class _SkipAction(BaseModel):
    """A new fact the model judged chatter (``kind: "momentary"``).

    Naming it tells a judgement apart from an oversight: a fact the response neither cites nor
    skips was forgotten and is asked again, a skipped one is settled. Without it every
    unaddressed fact looked forgotten, and asking chatter again alone got it stored.
    """

    fact_id: str


class _ConsolidationBatchResponse(BaseModel):
    """The writes an answer turns into (:meth:`_FactBatchResponse.to_actions`)."""

    creates: list[_CreateAction] = []
    updates: list[_UpdateAction] = []
    deletes: list[_DeleteAction] = []
    skips: list[_SkipAction] = []


def _validate_items(v: Any, handler: Any) -> Any:
    if not isinstance(v, list):
        return handler(v)
    kept: list[Any] = []
    for item in v:
        try:
            kept.extend(handler([item]))
        except ValidationError as exc:
            logger.warning(
                f"[CONSOLIDATION] dropped an invalid action from the response: {exc.errors()[0]['msg']}: "
                f"{str(item)[:300]!r}"
            )
    return handler(kept)


class _ObservationChange(BaseModel):
    """One existing observation a fact's answer entry judges."""

    model_config = ConfigDict(json_schema_extra=_advertise_required("observation_about", "effect"))

    observation_id: str
    #: Copied next to the fact's ``about`` before judging, so a lookalike name is seen: gemma-4
    #: judging by id alone named the fact's subject as the observation's and changed a lookalike's port.
    observation_about: str = ""
    #: The model's own verdict: "unrelated" leaves the observation alone, "repeats" attaches the
    #: fact as evidence, "changes"/"ends" rewrite it. Asked only for the fact's closest observations
    #: and the ones it touches: judging every observation about the subject, 99% were "unrelated".
    effect: str = ""
    #: The observation's text, copied for a touched one only — on every closest one it doubled a
    #: large model's output. Matches a "repeats" of this answer's own create (``to_actions``).
    observation_text: str = ""
    text: str = ""

    @field_validator("text", mode="before")
    @classmethod
    def sanitize_text(cls, v: str) -> str:
        return sanitize_llm_output(v) or ""


class _FactDecision(BaseModel):
    """One answer entry: everything one new fact does."""

    model_config = ConfigDict(
        json_schema_extra=_advertise_required("fact_id", "about", "kind", "existing", "adds", "new")
    )

    #: Empty when the model left it out: :meth:`_FactBatchResponse.to_actions` then takes it by position.
    fact_id: str = ""
    about: str = ""
    #: "momentary" records nothing, whatever else the entry says.
    kind: str = ""
    existing: list[_ObservationChange] = []
    #: "no": the fact only repeats or changes observations, and ``new`` is ignored.
    adds: str = ""
    new: list[str] = []
    same_as_fact: str | None = None

    @field_validator("new", mode="before")
    @classmethod
    def sanitize_new(cls, v: Any) -> Any:
        return [t for t in (sanitize_llm_output(x) or "" for x in v) if t.strip()] if isinstance(v, list) else v

    @field_validator("existing", mode="wrap")
    @classmethod
    def _drop_invalid(cls, v: Any, handler: Any) -> Any:
        return _validate_items(v, handler)


class _FactBatchResponse(BaseModel):
    """The consolidation answer: one entry per new fact, turned into actions by :meth:`to_actions`."""

    facts: list[_FactDecision] = []
    deletes: list[_DeleteAction] = []

    @field_validator("facts", mode="wrap")
    @classmethod
    def _drop_invalid(cls, v: Any, handler: Any) -> Any:
        return _validate_items(v, handler)

    def with_real_ids(self, real_id: dict[str, str]) -> "_FactBatchResponse":
        """The prompt's short ids (``F1``, ``O1``) back to the real ones; any other id is kept."""

        def real(x: str) -> str:
            return real_id.get(x.strip(), x)

        for f in self.facts:
            f.fact_id = real(f.fact_id)
            f.same_as_fact = real(f.same_as_fact) if f.same_as_fact else f.same_as_fact
            for change in f.existing:
                change.observation_id = real(change.observation_id)
        for d in self.deletes:
            d.observation_id = real(d.observation_id)
            d.merged_into = real(d.merged_into) if d.merged_into else d.merged_into
        return self

    def to_actions(
        self,
        pool_text: dict[str, str],
        earlier_states: dict[str, str],
        stated_after: Callable[[str, str], bool],
        marked: Callable[[str, str], bool],
    ) -> _ConsolidationBatchResponse:
        """The writes this answer stands for.

        ``stated_after(fact_id, observation_id)``: the observation was stated after the fact — the
        code compares the times, gemma-4 got them wrong both ways. ``marked``: the prompt told the
        model so (``(stated after this fact)`` or ``newer_than_input_facts``). A marked change adds
        the fact to the observation as its earlier state, in brackets after the current text, most
        recent first and at most :data:`_MAX_EARLIER_STATES` of them, and the fact creates nothing — its ``new`` would restate that earlier state as
        current. The code writes that note, not the model: asked for it, gemini-3.1-flash-lite
        wrote an older rule as the removal of the newer one ("until it was removed"), or repeated
        the whole observation. An unmarked change was written as if the fact were newer: the
        observation keeps its text and only cites the fact. ``earlier_states`` holds the batch's
        facts as such notes (their date and sentence, no words of ours: the observation keeps its
        own language), in the order they were listed.
        """
        fact_ids = list(earlier_states)
        notes: dict[str, list[str]] = {}
        # The text the notes follow: an undated fact sorts first and may change it before them.
        heads: dict[str, str] = {}
        # gemma-4 sometimes leaves out every entry's fact_id; one entry per fact, in order, is what was asked.
        if len(self.facts) == len(fact_ids):
            for f, fid in zip(self.facts, fact_ids):
                f.fact_id = f.fact_id or fid
        creates: dict[str, _CreateAction] = {}
        all_creates: list[_CreateAction] = []
        # One update per observation, carrying every fact that touched it: a repeat after a change
        # is more evidence for the change, not a second write of the old text. A newer change after
        # an older fact's earlier-state note replaces the note — the newer value wins, and the
        # older fact stays cited.
        updates: dict[str, _UpdateAction] = {}
        skips: list[_SkipAction] = []

        def cite(action: _CreateAction | _UpdateAction, fact_id: str) -> None:
            if fact_id not in action.source_fact_ids:
                action.source_fact_ids.append(fact_id)

        for f in self.facts:
            if not f.fact_id:
                continue
            if f.kind == "momentary":
                skips.append(_SkipAction(fact_id=f.fact_id))
                continue
            history = False
            for change in f.existing:
                oid = change.observation_id
                current = pool_text.get(oid)
                if change.effect not in ("repeats", "changes", "ends"):
                    continue
                if current is None and oid in fact_ids and change.text.strip() and change.effect != "repeats":
                    # A model recording a new fact sometimes names that fact as the observation to
                    # change. There is no such observation, and dropping it loses the fact: it is new.
                    f.new.insert(0, change.text)
                    f.adds = "yes"
                    continue
                if current is None:
                    # gemma-4 names an observation an earlier fact of this answer creates as "existing",
                    # with an invented id: its own copy of that observation's text says which one.
                    copied = {change.observation_text.strip(), change.text.strip()} - {""}
                    twin = next((c for c in all_creates if c.text.strip() in copied), None)
                    if twin is not None and change.effect == "repeats":
                        cite(twin, f.fact_id)
                    continue
                earlier = updates.get(oid)
                base = earlier.text if earlier is not None else current
                later = stated_after(f.fact_id, oid)
                if change.effect == "repeats" or (later and not marked(f.fact_id, oid)):
                    text = base
                elif later:
                    history = True
                    notes.setdefault(oid, []).append(f"({earlier_states[f.fact_id]})")
                    head = heads.setdefault(oid, base)
                    text = _with_earlier_states(head, notes[oid])
                elif not change.text.strip():
                    text = base
                else:
                    text = change.text
                if earlier is not None:
                    cite(earlier, f.fact_id)
                    earlier.text = text
                    continue
                updates[oid] = _UpdateAction(
                    observation_id=oid,
                    text=text,
                    source_fact_ids=[f.fact_id],
                    reason=f"{change.effect}: {f.about!r} / {change.observation_about!r}, later: {later}",
                )
            own = [] if history or f.adds == "no" else f.new
            for text in own:
                create = _CreateAction(text=text, source_fact_ids=[f.fact_id], reason=f"about {f.about!r}")
                creates.setdefault(f.fact_id, create)
                all_creates.append(create)
            # small models fill ``new`` with the repeated sentence too, and say so with "adds": "no".
            if not own and f.same_as_fact and (twin := creates.get(f.same_as_fact)) is not None:
                cite(twin, f.fact_id)
        return _ConsolidationBatchResponse(
            creates=all_creates, updates=list(updates.values()), deletes=self.deletes, skips=skips
        )


@dataclass
class _SourceAggregation:
    """Fields inherited by an observation from its source memories."""

    event_date: datetime | None
    occurred_start: datetime | None
    occurred_end: datetime | None
    mentioned_at: datetime | None
    tags: list[str]


def _aggregate_source_fields(source_mems: list[dict[str, Any]], tags: list[str] | None = None) -> _SourceAggregation:
    """Compute the observation fields inherited from a set of source memories.

    Temporal aggregation rules:
    - ``event_date``    — earliest across sources (min)
    - ``occurred_start`` — earliest across sources (min)
    - ``occurred_end``   — latest across sources (max)
    - ``mentioned_at``   — latest across sources (max)

    Fields remain ``None`` when no source memory carries that information, so
    observations are never stamped with an artificial timestamp.

    ``tags`` defaults to those of the first source memory when not explicitly
    provided (all memories in a consolidation batch share the same tag set).
    """
    effective_tags = tags if tags is not None else (source_mems[0].get("tags") or [] if source_mems else [])
    return _SourceAggregation(
        event_date=_min_date(m.get("event_date") for m in source_mems),
        occurred_start=_min_date(m.get("occurred_start") for m in source_mems),
        occurred_end=_max_date(m.get("occurred_end") for m in source_mems),
        mentioned_at=_max_date(m.get("mentioned_at") for m in source_mems),
        tags=effective_tags,
    )


def _end_sentence(text: str) -> str:
    """``text`` ending in a full stop, so a note added after it reads apart from it."""
    text = text.strip()
    return text if text[-1:] in ".!?)。！？）" else f"{text}."


#: Earlier-state notes an observation keeps. Unbounded, a topic that keeps coming up piles up
#: near-identical notes, and small models copying them loop until the output cap (#6264).
_MAX_EARLIER_STATES = 3


_EARLIER_STATE_START = re.compile(r"\s+(?=\(\d{4}-\d{2}-\d{2} \d{2}:\d{2}: )")


def _with_earlier_states(text: str, new_notes: list[str]) -> str:
    """``text`` with ``new_notes`` added to the notes it already has: newest first, duplicates and
    all but the newest :data:`_MAX_EARLIER_STATES` dropped. Each note starts with its date, so a
    plain sort orders them; the dropped facts stay cited by the observation."""
    head, *old = _EARLIER_STATE_START.split(text.strip())
    kept = sorted({*old, *new_notes}, reverse=True)[:_MAX_EARLIER_STATES]
    return " ".join([_end_sentence(head), *kept])


def _build_fact_response_model(fact_ids: list[str]) -> type[_FactBatchResponse]:
    """:class:`_FactBatchResponse` with this batch's fact ids and the verdicts pinned to enums.

    ``observation_id`` is left free on purpose: gemma-4 names an observation this same answer
    creates with an id of its own, which :meth:`_FactBatchResponse.to_actions` matches by its
    copied text — pinned to the pool's ids, a schema-enforcing model would have to pick a real,
    wrong observation instead."""

    class _Change(_ObservationChange):
        effect: str = Field(default="", json_schema_extra={"enum": ["unrelated", "repeats", "changes", "ends"]})

    class _Fact(_FactDecision):
        fact_id: str = Field(default="", json_schema_extra={"enum": list(fact_ids)})
        adds: str = Field(default="", json_schema_extra={"enum": ["yes", "no"]})
        kind: str = Field(default="", json_schema_extra={"enum": ["lasting", "momentary"]})
        existing: list[_Change] = []

    class _Constrained(_FactBatchResponse):
        facts: list[_Fact] = []

    return _Constrained


def _as_dt(v: "datetime | str | None") -> "datetime | None":
    """Coerce an ISO string to an aware UTC datetime. Recall results can carry timestamps as strings
    while the store's addressed reads hand back datetimes, so normalise before comparing. A stored
    year-1/9999 placeholder comes back naive and would break the comparison, so it reads as unknown."""
    return finite_utc(datetime.fromisoformat(v) if isinstance(v, str) else v)


def _prompt_time(v: "datetime | str | None", tz: tzinfo = timezone.utc) -> str | None:
    """Every time the consolidation prompt shows, in ONE format (``2026-10-21T09:48Z``).

    The model decides recency by comparing a fact's ``mentioned_at`` with an observation's, and the
    two used to reach it in different shapes: ``2026-10-21 09:48:00.010000+00:00`` for a fact,
    ``2026-10-21T10:48:00+00:00`` for an observation. gemini-3.1-flash-lite then read 09:48 as LATER
    than 10:48 on half the calls and let the older rule overwrite its amendment (#5938); one format
    took that call from 5/10 to 10/10. Minute precision: seconds and the sub-second offsets retain
    adds to order one document's facts carry nothing the model needs.

    Shown in the bank's zone with its offset (``2026-11-08T14:35+08:00``): the model copies the
    wall clock into the observation text, and a UTC wall clock read as local time (#6441). Every
    time in one prompt uses the same zone, so the single-format rule above still holds.
    """
    dt = _as_dt(v)
    if dt is None:
        return None
    return dt.astimezone(tz).isoformat(timespec="minutes").replace("+00:00", "Z")


def _min_date(dates: "Any") -> "datetime | None":
    """Return the minimum known datetime from an iterable (None and placeholders skipped)."""
    return min((d for d in map(_as_dt, dates) if d is not None), default=None)


def _max_date(dates: "Any") -> "datetime | None":
    """Return the maximum known datetime from an iterable (None and placeholders skipped)."""
    return max((d for d in map(_as_dt, dates) if d is not None), default=None)


async def _call_with_one_reask(
    llm_config: Any, call_kwargs: dict[str, Any], response_model: type[_FactBatchResponse]
) -> _FactBatchResponse:
    """The batch's answer, asking once more with the errors when the reply misses the schema.

    A bad entry is already dropped on its own (``_validate_items``); what lands here is a reply
    whose overall shape is wrong — a list instead of an object (json_repair's answer to two JSON
    values back to back, #5572), or a bad delete. Re-sending the same prompt at temperature 0
    returns the same reply, so the second call carries the errors. It appends to the first
    request, so the prompt cache still covers it. A second failure raises the ValidationError,
    and the caller's fail-fast + bisection takes over as before.
    """
    first = (await llm_config.call(**call_kwargs, skip_validation=True)).content
    if isinstance(first, _FactBatchResponse):  # a provider (or test double) that built it already
        return first
    try:
        return response_model.model_validate(first)
    except ValidationError as exc:
        errors = "\n".join(f"- {'.'.join(map(str, e['loc'])) or '(top level)'}: {e['msg']}" for e in exc.errors()[:10])
        logger.warning(f"[CONSOLIDATION] reply did not match the schema, asking again with the errors:\n{errors}")
        correction = (
            f"Your previous answer was discarded because it did not match the schema:\n{errors}\n"
            'Answer again with the same decisions as ONE JSON object, {"facts": [...], "deletes": [...]}, '
            "following the schema. Not a list, and nothing after the object."
        )
        messages = reask_messages(call_kwargs["messages"], first, correction)
        return (await llm_config.call(**call_kwargs | {"messages": messages})).content


# --- D2b: what the observation pass needs beyond the decision code --------
# Cut from upstream engine/consolidation/consolidator.py (c828c7e) by line range;
# every segment keeps its upstream text.

def _latest_time(*values: "datetime | str | None") -> "datetime | None":
    """When something was last true: the latest of its ``mentioned_at`` and ``occurred_*``.

    ``mentioned_at`` alone is not enough: a message sent on 07-10 in a session that started on
    07-01 keeps the session's 07-01 as ``mentioned_at`` and its own time only in ``occurred_*``
    (#2550). ``max`` over every time the row carries covers both.
    """
    times = [t for t in (_as_dt(v) for v in values) if t is not None]
    return max(times) if times else None


def _merge_min(a: "datetime | str | None", b: "datetime | str | None") -> "datetime | None":
    """SQL ``LEAST(a, COALESCE(b, a))`` in Python: the earlier of two times, ignoring None."""
    a, b = _as_dt(a), _as_dt(b)
    return a if b is None else b if a is None else min(a, b)


def _merge_max(a: "datetime | str | None", b: "datetime | str | None") -> "datetime | None":
    """SQL ``GREATEST(a, COALESCE(b, a))`` in Python: the later of two times, ignoring None."""
    a, b = _as_dt(a), _as_dt(b)
    return a if b is None else b if a is None else max(a, b)


#: How many of each fact's top-ranked observations its prompt line names.
_CLOSEST_SHOWN = 3


def _build_observations_for_llm(
    observations: "list[MemoryFact]",
    source_facts: "dict[str, MemoryFact]",
    newest_input_fact: "datetime | None" = None,
    tz: tzinfo = timezone.utc,
) -> list[dict[str, Any]]:
    """Serialize MemoryFact observations into dicts for the consolidation LLM prompt.

    An observation last true after every input fact gets ``newer_than_input_facts: true``: the batch
    is then older news for it, and the prompt's TIME section says it keeps its current value. The
    model is told the comparison instead of making it: gemini-3.1-flash-lite read 09:48 as later than
    10:48, or let a fact worded "was updated" win over the times it had just compared (#5938).
    """
    obs_list = []
    for obs in observations:
        # Rows written before #4799 may repeat an id thousands of times; show each source once.
        unique_ids = list(dict.fromkeys(obs.source_fact_ids or []))
        obs_data: dict[str, Any] = {
            "id": obs.id,
            "text": obs.text,
            "proof_count": len(unique_ids) or 1,
        }
        for key in ("occurred_start", "occurred_end", "mentioned_at"):
            if shown := _prompt_time(getattr(obs, key), tz):
                obs_data[key] = shown
        obs_time = _latest_time(obs.occurred_start, obs.occurred_end, obs.mentioned_at)
        if newest_input_fact and obs_time and obs_time > newest_input_fact:
            obs_data["newer_than_input_facts"] = True
        source_memories = []
        for sid in unique_ids:
            sf = source_facts.get(sid)
            if sf is None:
                continue
            # No ``context``: in a bank whose documents share one retain context it repeated the
            # same sentence on every source memory, ~11% of the prompt, and the observation's own
            # text already says what the fact means (#5996). The new facts carry none either.
            sf_data: dict[str, Any] = {"text": sf.text}
            for key in ("occurred_start", "occurred_end", "mentioned_at"):
                if shown := _prompt_time(getattr(sf, key), tz):
                    sf_data[key] = shown
            source_memories.append(sf_data)
        if source_memories:
            obs_data["source_memories"] = source_memories
        obs_list.append(obs_data)
    return obs_list


# Backoff for the OUTER batch retry ladder (the provider runs its own, independently).
# Deliberately short: it only has to ride out a blip, and the caller's adaptive
# bisection is the real recovery path for anything longer-lived.
_OUTER_RETRY_INITIAL_BACKOFF = 1.0
_OUTER_RETRY_MAX_BACKOFF = 8.0


class _BatchFailureClass(StrEnum):
    """How the batch retry loop must treat an exception from the LLM call."""

    PROPAGATE = "propagate"
    """Not a batch failure at all — re-raise so the caller's handler sees it."""

    FAIL_FAST = "fail_fast"
    """A re-send of the identical payload cannot help; fail the batch immediately."""

    RETRY = "retry"
    """Transport-shaped; an unchanged re-send may well succeed."""


def _classify_batch_failure(exc: Exception) -> _BatchFailureClass:
    """Decide how ``_consolidate_batch_with_llm`` should react to ``exc``.

    Before #3684 the loop caught bare ``Exception`` and retried everything on one
    ladder, on top of the provider's own. Three problems, in descending severity:

    1. ``ProviderRateLimitResetError`` is a *control signal*, not a failure: the
       provider told us when quota reopens, and ``execute_task`` turns it into a
       ``DeferOperation`` that reschedules the job for exactly then. Catching it
       here meant the defer never fired — the batch was reported failed, adaptive
       bisection re-hit the same quota wall on every sub-batch, and each memory
       ended up stamped ``consolidation_failed_at``. That flag is the exclusion
       predicate for pending consolidation and is cleared only by an explicit
       bank-wide reset, so a *transient* quota exhaustion permanently orphaned
       those facts. ``fact_extraction`` re-raises it for the same reason.
    2. A 401/403 is a permanent server misconfiguration. Same shape as (1): every
       memory in the bank would be marked failed because a key was wrong.
    3. Malformed or schema-invalid output is input-shaped. Consolidation pins
       ``llm_temperature_consolidation`` (0.0 by default) and this loop rebuilds a
       byte-identical payload, so a re-send asks a greedy decoder the same question
       and gets the same answer — the reporter measured twelve failures at the same
       character offset. Retrying still costs a full generation, and for a JSON
       parse error that is on top of the four the provider already burned. A
       schema-invalid reply has also already had its one re-ask with the errors
       (``_call_with_one_reask``), which does vary the input; failing that too, it lands here.

    ``FAIL_FAST`` is not "give up": the batch is still reported failed, so the
    caller's adaptive bisection halves it and tries again. That path *does* vary
    the input, which is what an input-shaped failure needs. It is the identical
    re-send at the same batch size that has nothing to offer.
    """
    if isinstance(exc, ProviderRateLimitResetError):
        return _BatchFailureClass.PROPAGATE
    # Duck-typed rather than importing a provider SDK's error class: every SDK we
    # front (openai, anthropic) exposes the HTTP status this way.
    if getattr(exc, "status_code", None) in (401, 403):
        return _BatchFailureClass.PROPAGATE
    if isinstance(exc, json.JSONDecodeError | ValidationError | OutputTooLongError):
        return _BatchFailureClass.FAIL_FAST
    # Providers that surface an empty/unusable body flag their own retryability.
    if getattr(exc, "retryable", None) is False:
        return _BatchFailureClass.FAIL_FAST
    return _BatchFailureClass.RETRY


def _norm_obs_text(text: str) -> str:
    """Whitespace-normalised observation text for exact-duplicate matching.

    Collapses runs of whitespace only; case is preserved. The reconciliation guard
    drops a CREATE on the premise that an exact-text match loses no information — but
    case-folding would also drop a create differing only in case (e.g. "TLS" vs "tls"),
    which *does* lose information, so we match case-sensitively.
    """
    return " ".join((text or "").split()).strip()


def _duplicate_create_target(
    create_text: str,
    shown_obs_by_text: "dict[str, MemoryFact]",
    update_texts: set[str],
) -> str | None:
    """Return a human label for what ``create_text`` duplicates, or None if novel.

    A CREATE is a duplicate when its normalised text matches an observation that was
    already shown to the LLM, or the text of an UPDATE issued in the same response
    (the model occasionally UPDATEs the twin to text X and also CREATEs X). Exact-text
    match means no information is lost by dropping the CREATE.
    """
    norm = _norm_obs_text(create_text)
    matched = shown_obs_by_text.get(norm)
    if matched is not None:
        return f"shown observation {str(matched.id)[:8]}"
    if norm in update_texts:
        return "an UPDATE in this response"
    return None
