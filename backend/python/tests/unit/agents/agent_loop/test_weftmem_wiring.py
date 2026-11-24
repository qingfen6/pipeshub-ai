"""PIPESHUB_ENABLE_WEFTMEM parsing, and that chat always carries the layer."""

from __future__ import annotations

from typing import TYPE_CHECKING

from app.agent_loop_lib.hooks.events import HookEvent
from app.agents.agent_loop.context import AgentContext
from app.agents.agent_loop.factory import PipesHubAgentFactory
from app.agents.agent_loop.weftmem_wiring import WEFTMEM_ENV_VAR, weftmem_enabled

if TYPE_CHECKING:
    import pytest


def test_off_unless_exactly_true(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(WEFTMEM_ENV_VAR, raising=False)
    assert not weftmem_enabled()
    for value, expected in (("true", True), ("TRUE", True), ("1", False), ("", False)):
        monkeypatch.setenv(WEFTMEM_ENV_VAR, value)
        assert weftmem_enabled() is expected


def test_chat_runs_the_layer_just_before_the_invariant_guard() -> None:
    context = AgentContext(org_id="org", user_id="user", user_email="u@example.com")
    hooks = PipesHubAgentFactory._build_hooks(
        context, transport_registry=None, model_name="m"
    )
    names = [
        mw.__qualname__.split(".<locals>")[0]
        for _, mw in hooks.on(HookEvent.PRE_MODEL)._stack
    ]
    shapers = [n for n in names if n.startswith("shape_")]
    assert shapers[-2:] == ["shape_memory_recall", "shape_context_invariants"]
