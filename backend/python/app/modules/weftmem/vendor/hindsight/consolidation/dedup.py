"""The pure semantic-observation dedup decision from Hindsight's consolidator.

Upstream: ``engine/consolidation/consolidator.py`` at c828c7e,
``_DEDUP_TOP_K`` and ``_DedupDecision``/``_DEDUP_PROMPT``/response parser
(lines 168-220, 192-219). The SQL nearest-neighbour probe and transactional fold
remain in ``weftmem/adapters/observation_consolidator.py`` because upstream's
versions depend on PostgreSQL and its memory service.
"""

from __future__ import annotations

import logging
from typing import Literal

from pydantic import BaseModel, field_validator

logger = logging.getLogger(__name__)

# Top-K existing observations probed by the new observation's own embedding.
DEDUP_TOP_K = 5


class DedupDecision(BaseModel):
    """Focused 1-by-1 verdict for whether a new observation duplicates an existing one."""

    action: Literal["merge", "keep"] = "keep"
    text: str = ""
    reason: str = ""

    @field_validator("action", mode="before")
    @classmethod
    def _normalize_action(cls, value: object) -> str:
        if isinstance(value, str):
            normalized = value.strip().lower()
            if normalized in {"merge", "keep"}:
                return normalized
        logger.warning(
            "Invalid consolidation dedup action %r; defaulting to keep", value
        )
        return "keep"


DEDUP_PROMPT = """You reconcile long-term memory observations. A NEW observation is about to be stored, and it is highly similar to an EXISTING one:

[NEW] {new}
[EXISTING] {existing}

Respond with ONLY one valid JSON object matching one of these shapes:

For duplicate facts:
{{"action": "merge", "text": "...", "reason": "..."}}

For distinct facts:
{{"action": "keep", "text": "", "reason": "..."}}

Do NOT use key=value lines, markdown fences, or any text outside the JSON object.

If they assert the SAME fact (wording aside), set "action" to "merge" and provide "text": a single observation that preserves EVERY detail from both. If they differ in ANY important detail — a number/quantity, a named entity or language, a negation, or a condition — set "action" to "keep" and "text" to an empty string."""


def dedup_decision_from_response(raw: object) -> DedupDecision:
    try:
        if isinstance(raw, DedupDecision):
            return raw
        if isinstance(raw, str):
            return DedupDecision.model_validate_json(raw)
        return DedupDecision.model_validate(raw)
    except ValueError as exc:
        logger.warning(
            "Invalid consolidation dedup response; defaulting to keep: %s", exc
        )
        return DedupDecision(action="keep", reason="invalid structured response")
