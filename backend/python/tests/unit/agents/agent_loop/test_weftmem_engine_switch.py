"""WeftMem backend switches: parsing, process cache, and fail-open."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import pytest

from app.agents.agent_loop import weftmem_wiring
from app.agents.agent_loop.context import AgentContext
from app.agents.agent_loop.weftmem_wiring import (
    INDEX_ENV_VAR,
    STORE_ENV_VAR,
    engine_for,
    index_kind,
    store_kind,
)
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Channel

if TYPE_CHECKING:
    from pytest import LogCaptureFixture, MonkeyPatch


@pytest.fixture(autouse=True)
def _isolated_process_cache(monkeypatch: MonkeyPatch) -> None:
    """Each test starts with a fresh process cache and no backend switches."""
    monkeypatch.setattr(weftmem_wiring, "_engines", {})
    monkeypatch.setattr(weftmem_wiring, "_warned_switch", set())
    monkeypatch.setattr(weftmem_wiring, "_warned_fallback", set())
    monkeypatch.delenv(STORE_ENV_VAR, raising=False)
    monkeypatch.delenv(INDEX_ENV_VAR, raising=False)


@pytest.mark.parametrize(
    ("store", "index"),
    [
        ("memory", "lexical"),
        ("memory", "qdrant"),
        ("neo4j", "lexical"),
        ("neo4j", "qdrant"),
    ],
)
def test_every_combination_parses_as_itself(store: str, index: str) -> None:
    assert store_kind(store) == store
    assert index_kind(index) == index


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "memory"),
        ("", "memory"),
        ("  Neo4j ", "neo4j"),
        ("postgres", "memory"),
    ],
)
def test_store_kind_falls_back_on_an_unknown_value(raw: str | None, expected: str) -> None:
    assert store_kind(raw) == expected


@pytest.mark.parametrize(
    ("raw", "expected"),
    [
        (None, "lexical"),
        ("", "lexical"),
        (" QDRANT ", "qdrant"),
        ("elastic", "lexical"),
    ],
)
def test_index_kind_falls_back_on_an_unknown_value(raw: str | None, expected: str) -> None:
    assert index_kind(raw) == expected


def test_an_illegal_value_warns_once(
    caplog: LogCaptureFixture, monkeypatch: MonkeyPatch
) -> None:
    monkeypatch.setenv(STORE_ENV_VAR, "redis")
    with caplog.at_level(logging.WARNING, logger=weftmem_wiring.logger.name):
        assert store_kind() == "memory"
        assert store_kind() == "memory"
    warnings = [r for r in caplog.records if "PIPESHUB_WEFTMEM_STORE" in r.getMessage()]
    assert len(warnings) == 1


def _context() -> AgentContext:
    return AgentContext(
        org_id="org-1",
        user_id="user-1",
        user_email="u@example.com",
        query="q",
        conversation_id="c1",
        config_service=object(),
        logger=logging.getLogger("weftmem-test"),
    )


def _forbid_real_backends(monkeypatch: MonkeyPatch) -> None:
    """A test that should stay in-process fails if it reaches a provider."""

    def _forbidden(*_args: object, **_kwargs: object) -> object:
        raise AssertionError("the default engine must not open a provider")

    monkeypatch.setattr(weftmem_wiring, "_build_engine", _forbidden)


async def test_the_default_engine_is_in_memory_and_lexical(
    monkeypatch: MonkeyPatch,
) -> None:
    _forbid_real_backends(monkeypatch)
    engine = await engine_for(_context())
    assert isinstance(engine._store, InMemoryMemoryStore)
    assert set(engine._channels) == {Channel.LEXICAL}
    assert isinstance(engine._channels[Channel.LEXICAL], InMemoryLexicalIndex)
    assert await engine_for(_context()) is engine


async def test_a_broken_real_backend_falls_back_and_warns_once(
    monkeypatch: MonkeyPatch, caplog: LogCaptureFixture
) -> None:
    monkeypatch.setenv(STORE_ENV_VAR, "neo4j")
    monkeypatch.setenv(INDEX_ENV_VAR, "qdrant")

    async def _broken(_context: AgentContext, _key: tuple[str, str]) -> object:
        raise ConnectionError("qdrant refused the connection")

    monkeypatch.setattr(weftmem_wiring, "_build_engine", _broken)
    with caplog.at_level(logging.WARNING, logger=weftmem_wiring.logger.name):
        first = await engine_for(_context())
        second = await engine_for(_context())
    assert first is second
    assert isinstance(first._store, InMemoryMemoryStore)
    assert set(first._channels) == {Channel.LEXICAL}
    warnings = [r for r in caplog.records if "unavailable" in r.getMessage()]
    assert len(warnings) == 1
