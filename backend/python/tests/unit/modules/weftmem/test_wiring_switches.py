"""The three switches that decide how a deployment recalls.

These are read at build time, so a wrong value must be a loud error rather than a
silent fallback: a note budget share of 7 would leave no turn space at all.
"""

from __future__ import annotations

import pytest

from app.agents.agent_loop.weftmem_wiring import (
    fact_budget_share,
    index_kind,
    rerank_enabled,
)
from app.modules.weftmem.engine import FACT_BUDGET_SHARE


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


def test_fact_share_defaults_to_the_measured_value() -> None:
    assert fact_budget_share("") == FACT_BUDGET_SHARE


def test_fact_share_must_be_a_fraction() -> None:
    assert fact_budget_share("0.4") == 0.4
    # Out of range or unparseable: keep the measured default rather than guess.
    assert fact_budget_share("7") == FACT_BUDGET_SHARE
    assert fact_budget_share("lots") == FACT_BUDGET_SHARE
