"""SUBSET of Hindsight's consolidation triage (MIT): ``fact_sentence`` only.

Upstream ``engine/consolidation/triage.py`` asks a *decision model* (a hosted
System One / Decisions API client, ``engine/decision_model.py``) whether a new
fact restates an observation. That client pulls in aiohttp sessions, the
global config, tracing and image handling, none of which WeftMem has, and the
triage is an optimisation that only saves LLM calls; skipping it changes cost,
not what is decided. The one function the rest of consolidation shares with
it is ``fact_sentence``, copied verbatim from upstream commit c828c7e.
"""

from typing import Any


def fact_sentence(fact: dict[str, Any]) -> str:
    # Facts render as "<sentence> | When: … | Where: … | Involving: …"; only the sentence is prose.
    return str(fact.get("text") or "").split(" | ")[0].strip()
