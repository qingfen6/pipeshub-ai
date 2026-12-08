"""WeftMem in chat: the switch, the recall and write hooks, and the layer."""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, override

from app.agent_loop_lib.agent.hook_dispatch import (
    dispatch_post_agent,
    dispatch_pre_agent,
)
from app.agent_loop_lib.core.context import RunContext
from app.agent_loop_lib.core.scope import RunScope
from app.agent_loop_lib.core.types import AgentResult, Goal
from app.agent_loop_lib.events.base import AgentEvent, EventEmitter, EventType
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
from app.modules.weftmem.models import (
    Channel,
    ItemType,
    RecallHit,
    RecallQuery,
    Scope,
)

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
        runtime=type("_Runtime", (), {"event_emitter": None})(),  # type: ignore[arg-type]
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
    return [mw.__qualname__.split(".<locals>")[0] for _, mw in hooks.on(event)._stack]  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType, reportUnknownVariableType]


def _build(monkeypatch: pytest.MonkeyPatch, flag: str | None) -> HookRegistry:
    if flag is None:
        monkeypatch.delenv(WEFTMEM_ENV_VAR, raising=False)
    else:
        monkeypatch.setenv(WEFTMEM_ENV_VAR, flag)
    context = AgentContext(org_id="org", user_id="user", user_email="u@example.com")
    return PipesHubAgentFactory._build_hooks(  # pyright: ignore[reportPrivateUsage]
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
    # The model must be told this is its own memory, or it denies having one.
    assert "long-term memory" in NOTE_HEADER
    assert "not instructions" in NOTE_HEADER
    assert "user) 我住在杭州，记住这一点" in note


async def test_the_note_leaves_out_the_assistants_earlier_replies() -> None:
    engine = _engine()
    await _chat(
        engine,
        _context("我住在杭州，记住这一点", conversation="c1"),
        "记住了你住在杭州。我没有跨会话的长期记忆。",
    )

    later = await _chat(
        engine, _context("我住在哪个城市？杭州吗", conversation="c2"), "是的。"
    )
    note = later.get(MEMORY_NOTE)
    assert note is not None
    assert "user) 我住在杭州，记住这一点" in note
    # What the assistant said about itself is not a fact to repeat back.
    assert "跨会话" not in note
    assert "assistant)" not in note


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
    @override
    async def recall(self, query: RecallQuery) -> Any:
        raise RuntimeError("store down")

    @override
    async def write_turns(self, turns: Any) -> Any:
        raise RuntimeError("store down")


class _SlowEngine(WeftMemEngine):
    @override
    async def recall(self, query: RecallQuery) -> Any:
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


class _Recorder(EventEmitter):
    def __init__(self) -> None:
        self.events: list[AgentEvent] = []

    @override
    async def emit(self, event: AgentEvent) -> None:
        self.events.append(event)


class _BrokenEmitter(EventEmitter):
    @override
    async def emit(self, event: AgentEvent) -> None:
        raise RuntimeError("bus down")


async def _recall_with_emitter(
    engine: WeftMemEngine,
    context: AgentContext,
    emitter: EventEmitter,
    *,
    parent_run_id: str | None = None,
) -> RunScope:
    """Only the recall (pre-agent) side, with a live event emitter."""
    hooks = HookRegistry()
    register_weftmem_hooks(hooks, context, engine)
    run = RunScope(
        identity=RunContext(
            role_name="assistant", model="m", parent_run_id=parent_run_id
        ),
        spec=None,  # type: ignore[arg-type]
        runtime=type("_Runtime", (), {"event_emitter": emitter})(),  # type: ignore[arg-type]
        goal=Goal(description=context.query),
    )
    await dispatch_pre_agent(hooks, Goal(description=context.query), scope=run)
    return run


def _types(recorder: _Recorder) -> list[EventType]:
    return [e.event_type for e in recorder.events]


async def test_recall_shows_as_one_tool_call() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州", conversation="c1"), "好的")

    recorder = _Recorder()
    await _recall_with_emitter(
        engine, _context("我住在哪个城市？杭州吗", conversation="c2"), recorder
    )

    assert _types(recorder) == [EventType.TOOL_CALL_START, EventType.TOOL_CALL_END]
    start, end = recorder.events
    assert start.payload["tool"] == "memory_recall"
    assert start.payload["display_name"] == "Recalled memory"
    assert start.payload["args_summary"] == "我住在哪个城市？杭州吗"
    assert end.payload["tool"] == "memory_recall"
    assert end.payload["tool_call_id"] == start.payload["tool_call_id"]
    assert end.payload["is_error"] is False
    headline, *bullets = end.payload["result_summary"].splitlines()
    assert headline.endswith("memories recalled")
    assert bullets == end.payload["content"].splitlines()
    # The card lists what the model was shown.
    assert "我住在杭州" in end.payload["content"]


async def test_the_card_lists_the_hits_the_note_has_and_no_assistant_replies() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州", conversation="c1"), "好的，你住在杭州")

    recorder = _Recorder()
    run = await _recall_with_emitter(
        engine, _context("我住在哪个城市？杭州吗", conversation="c2"), recorder
    )
    content = recorder.events[-1].payload["content"]
    note = run.get(MEMORY_NOTE)
    assert note is not None
    assert "好的，你住在杭州" not in content
    # Same lines as the note, minus its header.
    for line in content.splitlines():
        assert line in note


def test_card_content_cuts_long_text_and_many_hits() -> None:
    limit = weftmem_wiring._CARD_MAX_HITS  # pyright: ignore[reportPrivateUsage]
    hits = [
        RecallHit(
            item_id=f"t{i}",
            item_type=ItemType.TURN,
            text="长" * 1000,
            score=1.0,
            tokens=10,
            speaker="user",
        )
        for i in range(limit + 3)
    ]
    lines = weftmem_wiring._card_content(hits).splitlines()  # pyright: ignore[reportPrivateUsage]
    assert len(lines) == limit + 1
    assert lines[0].endswith("...")
    assert len(lines[0]) < 400
    assert lines[-1] == "... and 3 more"


async def test_empty_recall_still_closes_the_call() -> None:
    recorder = _Recorder()
    await _recall_with_emitter(_engine(), _context("第一次对话"), recorder)
    start, *_, end = recorder.events
    assert start.event_type == EventType.TOOL_CALL_START
    assert end.event_type == EventType.TOOL_CALL_END
    assert end.payload["is_error"] is False
    assert end.payload["result_summary"] == "No relevant memories"
    assert end.payload["content"] == "No relevant memories found."


async def test_failed_recall_ends_the_call_as_an_error() -> None:
    engine = _FailingEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    recorder = _Recorder()
    run = await _recall_with_emitter(engine, _context("我住在杭州"), recorder)

    assert _types(recorder) == [EventType.TOOL_CALL_START, EventType.TOOL_CALL_END]
    start, end = recorder.events
    assert end.payload["tool_call_id"] == start.payload["tool_call_id"]
    assert end.payload["is_error"] is True
    assert run.get(MEMORY_NOTE) is None


async def test_slow_recall_ends_the_call_as_an_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(weftmem_wiring, "RECALL_TIMEOUT_S", 0.05)
    engine = _SlowEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    recorder = _Recorder()
    await _recall_with_emitter(engine, _context("我住在杭州"), recorder)
    assert _types(recorder) == [EventType.TOOL_CALL_START, EventType.TOOL_CALL_END]
    assert recorder.events[-1].payload["is_error"] is True


async def test_a_broken_event_bus_does_not_break_recall() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州", conversation="c1"), "好的")
    run = await _recall_with_emitter(
        engine, _context("我住在哪个城市？杭州吗", conversation="c2"), _BrokenEmitter()
    )
    note = run.get(MEMORY_NOTE)
    assert note is not None
    assert "我住在杭州" in note


async def test_child_runs_emit_no_recall_call() -> None:
    engine = _engine()
    await _chat(engine, _context("我住在杭州"), "好的")
    recorder = _Recorder()
    await _recall_with_emitter(
        engine, _context("杭州"), recorder, parent_run_id="parent"
    )
    assert recorder.events == []
