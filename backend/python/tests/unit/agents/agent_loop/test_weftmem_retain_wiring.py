"""WeftMem in chat: a finished exchange is read for facts, after the answer.

The extractor is a script, not a model; what is under test is when it runs, on
what, and that nothing it does can reach the chat.
"""

from __future__ import annotations

import logging
import uuid
from datetime import UTC, datetime
from typing import TYPE_CHECKING, Any, override

import pytest

from app.agent_loop_lib.agent.hook_dispatch import (
    dispatch_post_agent,
    dispatch_pre_agent,
)
from app.agent_loop_lib.core.context import RunContext
from app.agent_loop_lib.core.scope import RunScope
from app.agent_loop_lib.core.types import AgentResult, Goal
from app.agent_loop_lib.hooks.registry import HookRegistry
from app.agents.agent_loop import weftmem_wiring
from app.agents.agent_loop.context import AgentContext
from app.agents.agent_loop.weftmem_wiring import (
    CHAT_CONTEXT,
    CONSOLIDATE_ENV_VAR,
    EXTRACT_ENV_VAR,
    drain_retains,
    extract_mode,
    register_weftmem_hooks,
)
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    IngestJob,
    ItemType,
    RecallQuery,
    RetainItem,
    Scope,
)

if TYPE_CHECKING:
    from collections.abc import Sequence

SCOPE = Scope(org_id="org-1", user_id="user-1")


class _Extractor:
    """Reads an item as one fact whose text is the item's content."""

    def __init__(self, *, fail: bool = False) -> None:
        super().__init__()
        self.items: list[RetainItem] = []
        self._fail = fail

    async def extract(self, scope: Scope, items: Sequence[RetainItem]) -> list[Fact]:
        self.items.extend(items)
        if self._fail:
            raise RuntimeError("model unavailable")
        return [
            Fact(
                fact_id=str(uuid.uuid5(uuid.NAMESPACE_URL, item.document_id)),
                scope=scope,
                kind=FactKind.WORLD,
                text=item.content.replace("\n", " / "),
                created_at=datetime.now(UTC),
                source_turn_ids=item.source_turn_ids,
                document_id=item.document_id,
                chunk_index=0,
            )
            for item in items
        ]


def _serve(monkeypatch: pytest.MonkeyPatch, script: _Extractor) -> None:
    """Make every chat use `script` instead of building a model-backed extractor."""

    def extractor_for(_context: AgentContext) -> _Extractor:
        return script

    monkeypatch.setattr(weftmem_wiring, "_extractor_for", extractor_for)


def _engine() -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )


def _context(query: str, *, llm: object | None = object()) -> AgentContext:
    return AgentContext(
        org_id="org-1",
        user_id="user-1",
        user_email="u@example.com",
        query=query,
        conversation_id="c1",
        llm=llm,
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
) -> None:
    hooks = HookRegistry()
    register_weftmem_hooks(hooks, context, engine)
    run = _run(context.query, parent_run_id=parent_run_id)
    goal = Goal(description=context.query)
    await dispatch_pre_agent(hooks, goal, scope=run)
    result = AgentResult(goal=goal, output=answer, success=success)
    await dispatch_post_agent(hooks, result, scope=run)
    await drain_retains()


async def _facts(engine: WeftMemEngine, query: str) -> list[str]:
    result = await engine.recall(
        RecallQuery(query=query, scope=SCOPE, item_types=frozenset({ItemType.FACT}))
    )
    return [hit.text for hit in result.hits]


@pytest.fixture
def extractor(monkeypatch: pytest.MonkeyPatch) -> _Extractor:
    script = _Extractor()
    _serve(monkeypatch, script)
    return script


def test_the_switch_is_off_unless_asked(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(EXTRACT_ENV_VAR, raising=False)
    assert extract_mode() == "off"
    for value, expected in (
        ("user", "user"),
        ("EXCHANGE", "exchange"),
        ("off", "off"),
        ("yes", "off"),
    ):
        monkeypatch.setenv(EXTRACT_ENV_VAR, value)
        assert extract_mode() == expected


async def test_off_reads_nothing(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.delenv(EXTRACT_ENV_VAR, raising=False)
    engine = _engine()
    await _chat(engine, _context("我住在杭州"), "好的。")

    assert extractor.items == []
    assert await _facts(engine, "杭州") == []


async def test_user_mode_reads_only_what_the_user_said(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    await _chat(engine, _context("I moved to Hangzhou last spring"), "Congratulations!")

    [item] = extractor.items
    assert item.content == "User: I moved to Hangzhou last spring"
    assert item.context == CHAT_CONTEXT
    assert item.document_id == f"turn:{item.source_turn_ids[0]}"
    assert len(item.source_turn_ids) == 1
    assert await _facts(engine, "Hangzhou") == ["User: I moved to Hangzhou last spring"]


async def test_exchange_mode_reads_both_sides(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "exchange")
    engine = _engine()
    await _chat(engine, _context("What is my plan?"), "You plan to visit Kyoto.")

    [item] = extractor.items
    assert item.content == "User: What is my plan?\nAssistant: You plan to visit Kyoto."
    assert len(item.source_turn_ids) == 2


async def test_the_same_exchange_again_replaces_instead_of_duplicating(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    await _chat(engine, _context("I keep two turtles"), "Nice.")
    await _chat(engine, _context("I keep two turtles"), "Nice.")

    # Same conversation, role and text give the same turn id and so the same
    # durable job; the second exchange finds it completed and reads nothing.
    assert len(extractor.items) == 1
    assert await _facts(engine, "turtles") == ["User: I keep two turtles"]


async def test_a_failing_extraction_never_reaches_the_chat(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    broken = _Extractor(fail=True)
    _serve(monkeypatch, broken)
    engine = _engine()
    with caplog.at_level(logging.ERROR, logger=weftmem_wiring.logger.name):
        await _chat(engine, _context("I keep two turtles"), "Nice.")

    assert "weftmem retain failed" in caplog.text
    # The turns are stored all the same.
    result = await engine.recall(RecallQuery(query="turtles", scope=SCOPE))
    assert [hit.text for hit in result.hits] == ["I keep two turtles"]


async def test_a_context_without_a_model_skips_extraction_and_says_so(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    with caplog.at_level(logging.WARNING, logger=weftmem_wiring.logger.name):
        await _chat(engine, _context("I keep two turtles", llm=None), "Nice.")

    assert "no chat model" in caplog.text
    assert await _facts(engine, "turtles") == []


async def test_a_burst_past_the_limit_is_deferred_not_lost(
    monkeypatch: pytest.MonkeyPatch,
    extractor: _Extractor,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    monkeypatch.setattr(weftmem_wiring, "EXTRACT_MAX_PENDING", 0)
    engine = _engine()
    with caplog.at_level(logging.WARNING, logger=weftmem_wiring.logger.name):
        await _chat(engine, _context("I keep two turtles"), "Nice.")

    assert extractor.items == []
    assert "weftmem retain queued" in caplog.text
    [job] = await _jobs(engine)
    assert job.status == "queued"

    # Room again: the next write replays the deferred job and runs its own.
    monkeypatch.setattr(weftmem_wiring, "EXTRACT_MAX_PENDING", 8)
    await _chat(engine, _context("I live in Hangzhou"), "Ok.")
    assert len(extractor.items) == 2
    assert await _jobs(engine) == []


async def test_sub_agents_and_failed_runs_read_nothing(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    await _chat(engine, _context("I keep two turtles"), "Nice.", parent_run_id="p")
    await _chat(engine, _context("I keep two turtles"), "Nice.", success=False)

    assert extractor.items == []


async def test_an_extraction_is_not_waited_for(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """The hook returns while the extraction is still running."""
    import asyncio

    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    release = asyncio.Event()

    class _Slow(_Extractor):
        @override
        async def extract(
            self, scope: Scope, items: Sequence[RetainItem]
        ) -> list[Fact]:
            await release.wait()
            return await super().extract(scope, items)

    slow = _Slow()
    _serve(monkeypatch, slow)
    engine = _engine()
    hooks = HookRegistry()
    context = _context("I keep two turtles")
    register_weftmem_hooks(hooks, context, engine)
    run = _run(context.query)
    goal = Goal(description=context.query)
    result = AgentResult(goal=goal, output="Nice.", success=True)

    await asyncio.wait_for(dispatch_post_agent(hooks, result, scope=run), 5)

    assert slow.items == []  # still waiting
    release.set()
    await drain_retains()
    assert len(slow.items) == 1


class _ObservingModel:
    """Reads the prompt's first fact and records it as an observation."""

    def __init__(self) -> None:
        super().__init__()
        self.calls = 0

    async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the port
        import re
        from types import SimpleNamespace

        self.calls += 1
        user = str(kwargs["messages"][1]["content"])
        aliases = re.findall(r"^\[(F\d+)\]", user, flags=re.MULTILINE)
        return SimpleNamespace(
            content={
                "facts": [
                    {
                        "fact_id": alias,
                        "about": "the user's turtles",
                        "kind": "lasting",
                        "existing": [],
                        "adds": "yes",
                        "new": ["The user keeps two turtles."],
                        "same_as_fact": None,
                    }
                    for alias in aliases[:1]
                ]
            }
        )


def _serve_llm(monkeypatch: pytest.MonkeyPatch, model: _ObservingModel) -> None:
    def llm_for(_context: AgentContext) -> _ObservingModel:
        return model

    monkeypatch.setattr(weftmem_wiring, "_llm_for", llm_for)


async def _observations(engine: WeftMemEngine) -> list[str]:
    result = await engine.recall(
        RecallQuery(
            query="turtles",
            scope=SCOPE,
            item_types=frozenset({ItemType.OBSERVATION}),
        )
    )
    return [hit.text for hit in result.hits]


async def test_consolidation_follows_extraction_when_asked(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    model = _ObservingModel()
    _serve_llm(monkeypatch, model)
    engine = _engine()

    await _chat(engine, _context("I keep two turtles"), "Nice.")

    assert len(extractor.items) == 1
    assert model.calls == 1
    assert await _observations(engine) == ["The user keeps two turtles."]


async def test_consolidation_is_off_unless_asked_for(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    monkeypatch.delenv(CONSOLIDATE_ENV_VAR, raising=False)
    model = _ObservingModel()
    _serve_llm(monkeypatch, model)
    engine = _engine()

    await _chat(engine, _context("I keep two turtles"), "Nice.")

    assert len(extractor.items) == 1
    assert model.calls == 0
    assert await _observations(engine) == []


async def test_a_failed_extraction_does_not_start_a_consolidation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    _serve(monkeypatch, _Extractor(fail=True))
    model = _ObservingModel()
    _serve_llm(monkeypatch, model)

    await _chat(_engine(), _context("I keep two turtles"), "Nice.")

    assert model.calls == 0


async def _jobs(engine: WeftMemEngine) -> list[IngestJob]:
    return await engine.store.pending_ingest_jobs(SCOPE, limit=10)


async def _resume(engine: WeftMemEngine, context: AgentContext) -> None:
    await weftmem_wiring._resume_pending_retains(  # pyright: ignore[reportPrivateUsage]
        engine, context, SCOPE, "resume"
    )
    await drain_retains()


async def test_a_failed_extraction_leaves_a_durable_job_that_replays(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    _serve(monkeypatch, _Extractor(fail=True))
    engine = _engine()
    await _chat(engine, _context("I keep two turtles"), "Nice.")

    [job] = await _jobs(engine)
    assert (job.status, job.attempts, job.error) == ("failed", 1, "RuntimeError")
    assert job.mode == "user"
    assert job.document_id.startswith("turn:")
    assert await _facts(engine, "turtles") == []

    # A restarted process has an empty task set and a working model.
    _serve(monkeypatch, _Extractor())
    await _resume(engine, _context("anything"))

    assert await _jobs(engine) == []
    assert await _facts(engine, "turtles") == ["User: I keep two turtles"]
    stored = await engine.store.get_ingest_job(SCOPE, job.job_id)
    assert stored is not None
    assert (stored.status, stored.attempts, stored.error) == ("completed", 2, None)


async def test_a_completed_job_is_not_replayed(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    await _chat(engine, _context("I keep two turtles"), "Nice.")
    assert len(extractor.items) == 1

    await _resume(engine, _context("anything"))

    assert len(extractor.items) == 1
    assert await _jobs(engine) == []


async def test_a_job_whose_turns_are_gone_is_marked_failed(
    monkeypatch: pytest.MonkeyPatch, extractor: _Extractor
) -> None:
    monkeypatch.setenv(EXTRACT_ENV_VAR, "user")
    engine = _engine()
    now = datetime.now(UTC)
    await engine.store.put_ingest_job(
        IngestJob(
            job_id="j1",
            scope=SCOPE,
            turn_ids=("ghost",),
            document_id="turn:ghost",
            created_at=now,
            updated_at=now,
        )
    )

    await _resume(engine, _context("anything"))

    stored = await engine.store.get_ingest_job(SCOPE, "j1")
    assert stored is not None
    assert (stored.status, stored.error) == ("failed", "source turns missing")
    assert extractor.items == []
