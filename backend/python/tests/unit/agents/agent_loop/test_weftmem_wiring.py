"""WeftMem in chat: the switch, the recall and write hooks, and the layer."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any

from app.agent_loop_lib.agent.hook_dispatch import (
    dispatch_post_agent,
    dispatch_pre_agent,
)
from app.agent_loop_lib.core.context import RunContext
from app.agent_loop_lib.core.scope import RunScope
from app.agent_loop_lib.core.types import AgentResult, Goal
from app.agent_loop_lib.hooks.events import HookEvent
from app.agent_loop_lib.hooks.middleware.builtin.memory_recall import MEMORY_NOTE
from app.agent_loop_lib.hooks.registry import HookRegistry
from app.agents.agent_loop import weftmem_wiring
from app.agents.agent_loop.context import AgentContext
from app.agents.agent_loop.factory import PipesHubAgentFactory
from app.agents.agent_loop.weftmem_wiring import (
    NOTE_HEADER,
    WEFTMEM_ENV_VAR,
    register_weftmem_hooks,
    weftmem_enabled,
)
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Channel, RecallQuery, Scope

if TYPE_CHECKING:
    import pytest


def _engine() -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )


def _context(
    query: str, *, user: str = "user-1", conversation: str = "c1"
) -> AgentContext:
    return AgentContext(
        org_id="org-1",
        user_id=user,
        user_email="u@example.com",
        query=query,
        conversation_id=conversation,
    )


def _run(query: str, *, parent_run_id: str | None = None) -> RunScope:
    return RunScope(
        identity=RunContext(
            role_name="assistant", model="m", parent_run_id=parent_run_id
        ),
        spec=None,  # type: ignore[arg-type]
        runtime=None,  # type: ignore[arg-type]
        goal=Goal(description=query),
    )


async def _chat(
    engine: WeftMemEngine,
    context: AgentContext,
    answer: Any,  # noqa: ANN401
    *,
    success: bool = True,
    parent_run_id: str | None = None,
) -> RunScope:
    """One run through both hooks: recall before, write after."""
    hooks = HookRegistry()
    register_weftmem_hooks(hooks, context, engine)
    run = _run(context.query, parent_run_id=parent_run_id)
    goal = Goal(description=context.query)
    await dispatch_pre_agent(hooks, goal, scope=run)
    result = AgentResult(goal=goal, output=answer, success=success)
    await dispatch_post_agent(hooks, result, scope=run)
    return run


async def _stored(engine: WeftMemEngine, query: str, user: str = "user-1") -> list[str]:
    result = await engine.recall(
        RecallQuery(query=query, scope=Scope(org_id="org-1", user_id=user))
    )
    return [hit.text for hit in result.hits]


def test_off_unless_exactly_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(WEFTMEM_ENV_VAR, raising=False)
    assert not weftmem_enabled()
    for value, expected in (("true", True), ("TRUE", True), ("1", False), ("", False)):
        monkeypatch.setenv(WEFTMEM_ENV_VAR, value)
        assert weftmem_enabled() is expected


def _event_hooks(hooks: HookRegistry, event: HookEvent) -> list[str]:
    return [mw.__qualname__.split(".<locals>")[0] for _, mw in hooks.on(event)._stack]


def _build(monkeypatch: pytest.MonkeyPatch, flag: str | None) -> HookRegistry:
    if flag is None:
        monkeypatch.delenv(WEFTMEM_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(WEFTMEM_ENV_VAR, flag)
    context = AgentContext(org_id="org", user_id="user", user_email="u@example.com")
    return PipesHubAgentFactory._build_hooks(
        context, transport_registry=None, model_name="m"
    )


def test_chat_runs_the_layer_just_before_the_invariant_guard(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    shapers = [
        n
        for n in _event_hooks(_build(monkeypatch, None), HookEvent.PRE_MODEL)
        if n.startswith("shape_")
    ]
    assert shapers[-2:] == ["shape_memory_recall", "shape_context_invariants"]


def test_switch_off_registers_no_memory_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _build(monkeypatch, None)
    assert "weftmem_recall" not in _event_hooks(hooks, HookEvent.PRE_AGENT)
    assert "weftmem_write" not in _event_hooks(hooks, HookEvent.POST_AGENT)


def test_switch_on_registers_both_hooks(monkeypatch: pytest.MonkeyPatch) -> None:
    hooks = _build(monkeypatch, "true")
    assert "weftmem_recall" in _event_hooks(hooks, HookEvent.PRE_AGENT)
    assert "weftmem_write" in _event_hooks(hooks, HookEvent.POST_AGENT)


async def test_a_later_conversation_recalls_an_earlier_one() -> None:
    engine = _engine()
    await _chat(
        engine, _context("我住在杭州，记住这一点", conversation="c1"), "好的，记住了。"
    )

    later = await _chat(
        engine, _context("我住在哪个城市？", conversation="c2"), "杭州。"
    )
    note = later.get(MEMORY_NOTE)
    assert note is not None
    assert note.startswith(NOTE_HEADER)
    assert "user) 我住在杭州，记住这一点" in note


async def test_nothing_recalled_leaves_no_note() -> None:
    run = await _chat(_engine(), _context("第一次对话"), "你好")
    assert run.get(MEMORY_NOTE) is None


async def test_memory_never_crosses_users() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州", user="user-1"), "好的")
    other = await _chat(engine, _context("我住在哪里？杭州吗", user="user-2"), "不知道")
    assert other.get(MEMORY_NOTE) is None


async def test_writes_the_users_words_and_the_answer_without_trailer() -> None:
    engine = _engine()
    await _chat(
        engine, _context("我住在杭州"), "已记住你住在杭州。\n\n---\nConfidence: High"
    )
    stored = await _stored(engine, "杭州")
    assert sorted(stored) == ["已记住你住在杭州。", "我住在杭州"]


async def test_failed_runs_and_child_runs_write_nothing() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州"), "x", success=False)
    await _chat(engine, _context("我住在杭州"), "x", parent_run_id="parent")
    assert await _stored(engine, "杭州") == []


async def test_child_runs_get_no_note() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州"), "好的")
    child = await _chat(engine, _context("杭州"), "x", parent_run_id="parent")
    assert child.get(MEMORY_NOTE) is None


async def test_a_retried_run_does_not_store_the_question_twice() -> None:
    engine = _engine()
    for _ in range(2):
        await _chat(engine, _context("我住在杭州"), "好的")
    assert sorted(await _stored(engine, "杭州")) == ["我住在杭州"]


async def test_non_text_output_stores_only_the_question() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州"), {"structured": True})
    assert await _stored(engine, "杭州") == ["我住在杭州"]


class _FailingEngine(WeftMemEngine):
    async def recall(self, query: RecallQuery) -> Any:  # noqa: ANN401
        raise RuntimeError("store down")

    async def write_turns(self, turns: Any) -> Any:  # noqa: ANN401
        raise RuntimeError("store down")


class _SlowEngine(WeftMemEngine):
    async def recall(self, query: RecallQuery) -> Any:  # noqa: ANN401
        await asyncio.sleep(60)


async def test_memory_outage_does_not_break_the_chat() -> None:
    engine = _FailingEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    run = await _chat(engine, _context("我住在杭州"), "好的")
    assert run.get(MEMORY_NOTE) is None


async def test_slow_recall_is_cut_off(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(weftmem_wiring, "RECALL_TIMEOUT_S", 0.05)
    engine = _SlowEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    run = await _chat(engine, _context("我住在杭州"), "好的")
    assert run.get(MEMORY_NOTE) is None


async def test_runs_without_an_authenticated_user_are_skipped() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州", user=""), "好的")
    assert await _stored(engine, "杭州") == []
