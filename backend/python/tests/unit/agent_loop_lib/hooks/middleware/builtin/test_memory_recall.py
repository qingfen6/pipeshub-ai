"""Tests for the memory_recall context layer."""

from __future__ import annotations

import pytest

from app.agent_loop_lib.agent.hook_dispatch import dispatch_pre_model
from app.agent_loop_lib.context.base import ContextBudget
from app.agent_loop_lib.context.pipeline import (
    OPTIONAL_LAYERS,
    ContextProfile,
    build_context_pipeline,
)
from app.agent_loop_lib.context.protection import current_request_index
from app.agent_loop_lib.core.context import RunContext
from app.agent_loop_lib.core.messages import (
    AssistantMessage,
    Message,
    ToolCall,
    ToolMessage,
    UserMessage,
)
from app.agent_loop_lib.core.scope import RunScope, TurnScope
from app.agent_loop_lib.core.types import Goal
from app.agent_loop_lib.hooks.events import HookEvent
from app.agent_loop_lib.hooks.middleware.builtin.memory_recall import (
    MEMORY_NOTE,
    shape_memory_recall,
)
from app.agent_loop_lib.hooks.registry import HookRegistry

BUDGET = ContextBudget(max_tokens=100_000)
REQUEST = "Where did I say I live?"
NOTE = "Remembered from earlier conversations: the user lives in Hangzhou."


def _run(note: str | None = NOTE, *, parent_run_id: str | None = None) -> RunScope:
    run = RunScope(
        identity=RunContext(
            role_name="assistant", model="m", parent_run_id=parent_run_id
        ),
        spec=None,
        runtime=None,
        goal=Goal(description=REQUEST),
    )
    run.set(MEMORY_NOTE, note)
    return run


def _history() -> list[Message]:
    return [
        UserMessage(content="Earlier question"),
        AssistantMessage(content="Earlier answer"),
        UserMessage(content=REQUEST),
    ]


def _hooks(profile: ContextProfile | None = None) -> HookRegistry:
    hooks = HookRegistry()
    if profile is None:
        hooks.on(HookEvent.PRE_MODEL).use(shape_memory_recall())
    else:
        for layer in build_context_pipeline(profile):
            hooks.on(HookEvent.PRE_MODEL).use(layer)
    return hooks


async def _send(
    messages: list[Message],
    run: RunScope,
    *,
    hooks: HookRegistry | None = None,
    budget: ContextBudget = BUDGET,
    turn: int = 0,
) -> list[Message]:
    return await dispatch_pre_model(
        hooks or _hooks(),
        messages,
        budget,
        turn_index=turn,
        scope=TurnScope(run=run, turn_index=turn),
    )


def _notes(sent: list[Message]) -> list[int]:
    return [
        i
        for i, m in enumerate(sent)
        if isinstance(m, UserMessage) and m.injected and m.content == NOTE
    ]


@pytest.mark.asyncio
async def test_note_goes_directly_before_the_current_request() -> None:
    history = _history()
    sent = await _send(history, _run())
    assert _notes(sent) == [2]
    assert sent[3].content == REQUEST
    # The request is still what the protection rules call the current one.
    assert current_request_index(sent) == 3
    # The stored history is untouched; the note exists only in what is sent.
    assert len(history) == 3


@pytest.mark.asyncio
async def test_no_note_leaves_messages_alone() -> None:
    history = _history()
    assert await _send(history, _run(None)) == history
    assert await _send(history, _run("")) == history


@pytest.mark.asyncio
async def test_child_runs_do_not_get_the_note() -> None:
    sent = await _send(_history(), _run(parent_run_id="parent"))
    assert _notes(sent) == []


@pytest.mark.asyncio
async def test_note_that_does_not_fit_is_dropped_not_forced() -> None:
    tight = ContextBudget(max_tokens=60, reserved_output_tokens=0)
    history = _history()
    sent = await _send(history, _run("memory " * 500), budget=tight)
    assert sent == history


@pytest.mark.asyncio
async def test_note_stays_put_across_the_turns_of_a_run() -> None:
    """Later turns add tool calls after the request; the note must keep its
    place so the prefix up to the request is identical on every call."""
    run = _run()
    first = await _send(_history(), run, turn=0)
    later_history = [
        *_history(),
        AssistantMessage(tool_calls=[ToolCall(id="c1", name="search", arguments={})]),
        ToolMessage(content="result", tool_call_id="c1"),
    ]
    second = await _send(later_history, run, turn=1)
    assert _notes(first) == _notes(second) == [2]
    assert second[: len(first)] == first


@pytest.mark.asyncio
async def test_full_pipeline_keeps_the_note_and_the_invariants() -> None:
    sent = await _send(_history(), _run(), hooks=_hooks(ContextProfile()))
    assert _notes(sent) == [2]
    assert current_request_index(sent) == 3


@pytest.mark.asyncio
async def test_profile_can_switch_the_layer_off() -> None:
    profile = ContextProfile(disabled=frozenset({"memory_recall"}))
    sent = await _send(_history(), _run(), hooks=_hooks(profile))
    assert _notes(sent) == []


def test_layer_is_registered_as_optional() -> None:
    assert "memory_recall" in OPTIONAL_LAYERS
