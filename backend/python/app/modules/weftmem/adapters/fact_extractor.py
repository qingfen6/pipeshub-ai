# pyright: reportUnknownMemberType=false, reportUnknownArgumentType=false, reportUnknownVariableType=false
"""Turn a session's turns into Hindsight-style facts, in WeftMem's shape.

The vendored extractor answers with Hindsight's `Fact` (narrative text carrying
the Where/When/Involving dimensions inline, plus entities and an event window);
this adapter maps that onto WeftMem's `Fact`, which also needs a scope, ids,
source turns and a creation time. Nothing is interpreted: the dimension-bearing
text is kept verbatim because it is what recall matches and what the note shows.

Extraction runs per session, not per turn: a fact usually spans several turns
("我住在宁波" needs the speaker's introduction), and one call per session costs a
fraction of one call per turn.
"""

from __future__ import annotations

import sys
import uuid
from collections.abc import Awaitable, Callable
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, cast

from app.modules.weftmem.adapters.hindsight_config import HindsightRetainConfig
from app.modules.weftmem.models import Fact, FactKind, Scope, Turn
from app.modules.weftmem.vendor.hindsight.retain import fact_extraction

if TYPE_CHECKING:
    from collections.abc import Sequence

    from app.modules.weftmem.vendor.hindsight.llm_interface import LLMInterface

#: (facts, token usage per chunk, totals). The vendored module sits outside
#: pyright's scope (pyproject excludes it), so its signature arrives as
#: partially unknown; the shape we rely on is stated once, here.
_Extract = Callable[..., Awaitable[tuple[list[Any], list[tuple[str, int]], Any]]]
_extract_facts: _Extract = cast("_Extract", fact_extraction.extract_facts_from_text)


async def _extract_with_retry(
    *args: Any, **kwargs: Any  # noqa: ANN401 - mirrors the vendored call
) -> tuple[list[Any], list[tuple[str, int]], Any]:
    """One retry, because a malformed JSON answer is a transient model fault.

    Extraction is idempotent, so retrying costs a call and nothing else. A
    second failure is raised: a session that silently yields no facts looks
    like a conversation that said nothing memorable.
    """
    try:
        return await _extract_facts(*args, **kwargs)
    except Exception as exc:
        sys.stderr.write(f"[weftmem] extraction retry after {exc!r}\n")
        return await _extract_facts(*args, **kwargs)

__all__ = ["FactExtractor", "render_session"]

# A fixed namespace keeps fact ids stable across re-ingestion of the same text,
# so re-running an evaluation replaces facts instead of duplicating them.
_FACT_NAMESPACE = uuid.UUID("6f9a1d4e-2b3c-5d7e-8f90-1a2b3c4d5e6f")


def render_session(turns: Sequence[Turn]) -> str:
    """One session as the extractor should read it: speaker-labelled lines."""
    return "\n".join(f"{turn.speaker}: {turn.text}" for turn in turns)


class FactExtractor:
    def __init__(
        self,
        llm: LLMInterface,
        config: HindsightRetainConfig | None = None,
        *,
        now: datetime | None = None,
    ) -> None:
        self._llm = llm
        super().__init__()
        self._config = config or HindsightRetainConfig()
        # Injectable only so tests can assert on a stable created_at.
        self._created_at = now or datetime.now(UTC)

    async def extract_session(
        self, scope: Scope, turns: Sequence[Turn]
    ) -> list[Fact]:
        """Extract facts from one session. An empty session yields no facts; a
        failed call raises, because a silently empty session would look like a
        conversation that said nothing memorable."""
        if not turns:
            return []
        extracted, _, _ = await _extract_with_retry(
            text=render_session(turns),
            event_date=turns[0].occurred_at,
            llm_config=self._llm,
            config=self._config,
            context="",
        )
        source_ids = tuple(turn.turn_id for turn in turns)
        return [
            self._to_fact(scope, item, source_ids)
            for item in extracted
            if item.fact.strip()
        ]

    def _to_fact(
        self, scope: Scope, item: object, source_ids: tuple[str, ...]
    ) -> Fact:
        # Hindsight's Fact is a dataclass from vendored code, so its fields are
        # read by name rather than typed here: coupling the type would drag the
        # whole vendored extraction package into this module's annotations.
        text = str(getattr(item, "fact"))
        occurred_start = getattr(item, "occurred_start", None)
        occurred_end = getattr(item, "occurred_end", None)
        entities = tuple(str(e) for e in (getattr(item, "entities", None) or ()))
        kind = (
            FactKind.EXPERIENCE
            if str(getattr(item, "fact_type", "world")) == "experience"
            else FactKind.WORLD
        )
        return Fact(
            fact_id=str(uuid.uuid5(_FACT_NAMESPACE, f"{scope.org_id}/{scope.user_id}/{scope.agent_id}/{text}")),
            scope=scope,
            kind=kind,
            text=text,
            entities=entities,
            valid_from=_parse(occurred_start),
            valid_to=_parse(occurred_end),
            created_at=self._created_at,
            source_turn_ids=source_ids,
        )


def _parse(value: object) -> datetime | None:
    """The extractor returns ISO date strings (sometimes bare dates)."""
    if isinstance(value, datetime):
        return value if value.tzinfo else value.replace(tzinfo=UTC)
    if isinstance(value, str) and value:
        try:
            parsed = datetime.fromisoformat(value)
        except ValueError:
            return None
        return parsed if parsed.tzinfo else parsed.replace(tzinfo=UTC)
    return None
