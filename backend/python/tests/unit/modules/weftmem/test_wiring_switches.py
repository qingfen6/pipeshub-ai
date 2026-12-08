"""The three switches that decide how a deployment recalls.

These are read at build time, so a wrong value must be a loud error rather than a
silent fallback: a note budget share of 7 would leave no turn space at all.
"""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.agents.agent_loop.weftmem_wiring import (
    GRAPH_ENV_VAR,
    TEMPORAL_ENV_VAR,
    combined_scoring_enabled,
    fact_budget_share,
    graph_enabled,
    index_kind,
    rerank_enabled,
    temporal_enabled,
    with_extra_arms,
)
from app.modules.weftmem.engine import FACT_BUDGET_SHARE
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Channel

if TYPE_CHECKING:
    import pytest

    from app.modules.weftmem.ports import SearchIndex


def test_dense_is_an_index_kind() -> None:
    assert index_kind("dense") == "dense"


def test_unknown_index_kind_falls_back_to_lexical() -> None:
    # A bad value must not refuse chat: it falls back and warns once, the rule
    # the other backend switches follow.
    assert index_kind("vector") == "lexical"


def test_rerank_is_off_unless_asked_for() -> None:
    assert rerank_enabled("") is False
    assert rerank_enabled("off") is False
    assert rerank_enabled("ON") is True
    assert rerank_enabled("1") is True


def test_combined_scoring_is_opt_in() -> None:
    assert combined_scoring_enabled("") is False
    assert combined_scoring_enabled("off") is False
    assert combined_scoring_enabled("on") is True


def test_fact_share_defaults_to_the_measured_value() -> None:
    assert fact_budget_share("") == FACT_BUDGET_SHARE


def test_fact_share_must_be_a_fraction() -> None:
    assert fact_budget_share("0.4") == 0.4
    # Out of range or unparseable: keep the measured default rather than guess.
    assert fact_budget_share("7") == FACT_BUDGET_SHARE
    assert fact_budget_share("lots") == FACT_BUDGET_SHARE


def test_temporal_is_off_unless_asked_for() -> None:
    assert temporal_enabled("") is False
    assert temporal_enabled("off") is False
    assert temporal_enabled("ON") is True
    # Not one of the two values: off, with a warning, never an exception.
    assert temporal_enabled("1") is False


def test_the_temporal_arm_is_added_only_when_the_switch_is_on(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryMemoryStore()
    channels: dict[Channel, SearchIndex] = {Channel.LEXICAL: InMemoryLexicalIndex()}

    monkeypatch.delenv(TEMPORAL_ENV_VAR, raising=False)
    assert set(with_extra_arms(store, channels)) == {Channel.LEXICAL}

    monkeypatch.setenv(TEMPORAL_ENV_VAR, "on")
    with_arm = with_extra_arms(store, channels)
    assert set(with_arm) == {Channel.LEXICAL, Channel.TEMPORAL}
    # The caller's mapping is not modified: engines are built from copies.
    assert set(channels) == {Channel.LEXICAL}


def test_graph_is_off_unless_asked_for() -> None:
    assert graph_enabled("") is False
    assert graph_enabled("off") is False
    assert graph_enabled("ON") is True
    assert graph_enabled("1") is False


def test_each_arm_is_added_by_its_own_switch(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    store = InMemoryMemoryStore()
    channels: dict[Channel, SearchIndex] = {Channel.LEXICAL: InMemoryLexicalIndex()}

    monkeypatch.setenv(GRAPH_ENV_VAR, "on")
    monkeypatch.delenv(TEMPORAL_ENV_VAR, raising=False)
    assert set(with_extra_arms(store, channels)) == {
        Channel.LEXICAL,
        Channel.STRUCTURAL,
    }

    monkeypatch.setenv(TEMPORAL_ENV_VAR, "on")
    assert set(with_extra_arms(store, channels)) == {
        Channel.LEXICAL,
        Channel.STRUCTURAL,
        Channel.TEMPORAL,
    }


async def test_warm_up_reads_nobodys_memory_and_never_raises(
    caplog: pytest.LogCaptureFixture,
) -> None:
    from app.agents.agent_loop import weftmem_wiring
    from app.modules.weftmem.models import RecallQuery

    seen: list[RecallQuery] = []

    class _Engine:
        def __init__(self, *, fail: bool) -> None:
            self._fail = fail

        async def recall(self, query: RecallQuery) -> None:
            seen.append(query)
            if self._fail:
                raise RuntimeError("index down")

    await weftmem_wiring.warm_up(_Engine(fail=False))  # type: ignore[arg-type]
    caplog.set_level("WARNING", logger=weftmem_wiring.logger.name)
    await weftmem_wiring.warm_up(_Engine(fail=True))  # type: ignore[arg-type]

    assert len(seen) == 2
    assert {q.scope.org_id for q in seen} == {"weftmem-warm-up"}
    assert any("warm-up skipped" in r.getMessage() for r in caplog.records)


def test_a_question_is_not_a_fact_about_the_user() -> None:
    from app.agents.agent_loop.weftmem_wiring import CHAT_CONTEXT

    assert "question the user asks is not a fact" in CHAT_CONTEXT.lower()
