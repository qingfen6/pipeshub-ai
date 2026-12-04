"""Consolidation at the product's edge: the switch, the call site, the subset.

What consolidation decides is tested in `test_observation_consolidator.py`; here
are the pieces around it: when it runs, that it can never fail the caller, and
that the vendored code it stands on is still the self-contained subset it says it
is.
"""

from __future__ import annotations

import ast
import asyncio
from datetime import UTC, datetime
from pathlib import Path
from types import SimpleNamespace
from typing import TYPE_CHECKING, Any

import pytest

import app.modules.weftmem.vendor.hindsight as hindsight_vendor
from app.agents.agent_loop import weftmem_wiring
from app.agents.agent_loop.weftmem_wiring import (
    CONSOLIDATE_ENV_VAR,
    consolidate_enabled,
    consolidate_observations,
)
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    ItemType,
    RecallQuery,
    Scope,
)

if TYPE_CHECKING:
    pass

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
WALK_1 = datetime(2022, 10, 25, tzinfo=UTC)
WALK_2 = datetime(2023, 1, 3, tzinfo=UTC)


def _walk(n: int, when: datetime) -> Fact:
    return Fact(
        fact_id=f"walk-{n}",
        scope=SCOPE,
        kind=FactKind.WORLD,
        text=f"Nate took his turtles for a walk | When: {when:%Y-%m-%d}",
        entities=("Nate", "turtles"),
        valid_from=when,
        valid_to=when,
        created_at=NOW,
        source_turn_ids=(f"t{n}",),
    )


class _Model:
    """Reads the prompt's fact ids and records everything as one observation."""

    def __init__(self, *, gate: asyncio.Event | None = None) -> None:
        super().__init__()
        self.calls = 0
        self.in_flight = 0
        self.max_in_flight = 0
        self._gate = gate

    async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the port
        import re

        self.calls += 1
        self.in_flight += 1
        self.max_in_flight = max(self.max_in_flight, self.in_flight)
        try:
            if self._gate is not None:
                await self._gate.wait()
            user = str(kwargs["messages"][1]["content"])
            aliases = re.findall(r"^\[(F\d+)\]", user, flags=re.MULTILINE)
            facts = [
                {
                    "fact_id": alias,
                    "about": "Nate's turtles",
                    "kind": "lasting",
                    "existing": [],
                    "adds": "yes" if alias == aliases[0] else "no",
                    "new": ["Nate took his turtles for a walk twice."]
                    if alias == aliases[0]
                    else [],
                    "same_as_fact": None if alias == aliases[0] else aliases[0],
                }
                for alias in aliases
            ]
            return SimpleNamespace(content={"facts": facts})
        finally:
            self.in_flight -= 1


def _engine() -> WeftMemEngine:
    return WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )


# --- the switch and the fail-open call site -------------------------------


def test_consolidation_is_off_unless_asked_for(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONSOLIDATE_ENV_VAR, raising=False)

    assert consolidate_enabled() is False
    assert consolidate_enabled("off") is False
    assert consolidate_enabled("ON") is True


def test_a_bad_value_falls_back_to_off_and_warns_once(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(weftmem_wiring, "_warned_switch", set())
    caplog.set_level("WARNING", logger=weftmem_wiring.logger.name)

    assert consolidate_enabled("sure") is False
    assert consolidate_enabled("sure") is False

    warned = [r for r in caplog.records if CONSOLIDATE_ENV_VAR in r.getMessage()]
    assert len(warned) == 1


async def test_off_does_not_call_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONSOLIDATE_ENV_VAR, raising=False)
    model = _Model()
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1), _walk(2, WALK_2)])

    report = await consolidate_observations(engine, model, SCOPE)  # type: ignore[arg-type]

    assert report is None
    assert model.calls == 0


async def test_on_turns_the_pending_facts_into_an_observation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1), _walk(2, WALK_2)])

    report = await consolidate_observations(engine, _Model(), SCOPE)  # type: ignore[arg-type]

    assert report is not None
    assert (report.facts_read, report.created) == (2, 1)
    result = await engine.recall(
        RecallQuery(
            query="turtles walk",
            scope=SCOPE,
            item_types=frozenset({ItemType.OBSERVATION}),
        )
    )
    assert [h.text for h in result.hits] == ["Nate took his turtles for a walk twice."]


async def test_a_failing_recall_never_raises_out_of_the_call_site(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    caplog.set_level("WARNING", logger=weftmem_wiring.logger.name)
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1)])

    async def broken(_query: RecallQuery) -> None:
        raise RuntimeError("index down")

    monkeypatch.setattr(engine, "recall", broken)

    report = await consolidate_observations(engine, _Model(), SCOPE)  # type: ignore[arg-type]

    assert report is None
    assert any("consolidation skipped" in r.getMessage() for r in caplog.records)
    # Nothing was marked: the fact is still waiting for the next pass.
    assert len(await engine.pending_consolidation(SCOPE, limit=5)) == 1


async def test_two_passes_for_one_scope_do_not_overlap(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    monkeypatch.setattr(weftmem_wiring, "_consolidation_locks", {})
    gate = asyncio.Event()
    model = _Model(gate=gate)
    engine = _engine()
    _ = await engine.write_facts([_walk(1, WALK_1), _walk(2, WALK_2)])

    first = asyncio.create_task(consolidate_observations(engine, model, SCOPE))  # type: ignore[arg-type]
    second = asyncio.create_task(consolidate_observations(engine, model, SCOPE))  # type: ignore[arg-type]
    await asyncio.sleep(0.05)
    gate.set()
    reports = await asyncio.gather(first, second)

    assert model.max_in_flight == 1
    # The second pass found nothing left to read.
    assert sorted(r.facts_read for r in reports if r is not None) == [0, 2]


# --- the vendored subset ---------------------------------------------------

VENDOR_ROOT = Path(hindsight_vendor.__file__).parent
CONSOLIDATION_DIR = VENDOR_ROOT / "consolidation"
# Modules that talk to PostgreSQL or the host; none may be imported, at module
# level or from inside a function (upstream hides its cycles there).
FORBIDDEN = (
    "asyncpg",
    "db",
    "db_utils",
    "task_backend",
    "memories",
    "attachment_store",
    "audit",
    "bank_life",
    "chunk_ids",
    "schema",
    "metrics",
    "decision_model",
    "llm_wrapper",
)


def _consolidation_files() -> list[Path]:
    return sorted(CONSOLIDATION_DIR.glob("*.py"))


@pytest.mark.parametrize("path", _consolidation_files(), ids=lambda p: p.name)
def test_consolidation_subset_has_no_upstream_package_or_db_imports(path: Path) -> None:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for node in ast.walk(tree):  # walk() also reaches imports inside functions
        if isinstance(node, ast.ImportFrom):
            module = node.module or ""
            names = [module.split(".")[-1], *(a.name for a in node.names)]
            if "hindsight_api" in module:
                offenders.append(f"{node.lineno}: from {module}")
            if node.level > 0 and any(n in FORBIDDEN for n in names[:1]):
                offenders.append(f"{node.lineno}: from {'.' * node.level}{module}")
            if node.level > 0:
                # Resolve against the directory the file really lives in.
                base = path.parent
                for _ in range(node.level - 1):
                    base = base.parent
                target = base.joinpath(*module.split(".")) if module else base
                if not (
                    target.with_suffix(".py").exists()
                    or (target / "__init__.py").exists()
                ):
                    offenders.append(f"{node.lineno}: unresolved .{module}")
        elif isinstance(node, ast.Import):
            offenders.extend(
                f"{node.lineno}: import {a.name}"
                for a in node.names
                if a.name.split(".")[0] in FORBIDDEN or "hindsight_api" in a.name
            )
    assert offenders == []


def test_consolidation_subset_files_declare_themselves() -> None:
    for name in ("consolidator.py", "triage.py"):
        head = (CONSOLIDATION_DIR / name).read_text(encoding="utf-8")[:200]
        assert head.lstrip('"').startswith("SUBSET"), name


def test_vendored_answer_schema_turns_repeats_into_one_create() -> None:
    """The decision function itself, without our wrapper around it."""
    from app.modules.weftmem.vendor.hindsight.consolidation.consolidator import (
        _FactBatchResponse,
    )

    answer = _FactBatchResponse.model_validate(
        {
            "facts": [
                {
                    "fact_id": "a",
                    "about": "x",
                    "kind": "lasting",
                    "existing": [],
                    "adds": "yes",
                    "new": ["Nate walked his turtles twice."],
                },
                {
                    "fact_id": "b",
                    "about": "x",
                    "kind": "lasting",
                    "existing": [],
                    "adds": "no",
                    "new": [],
                    "same_as_fact": "a",
                },
            ]
        }
    )

    actions = answer.to_actions(
        {}, {"a": "A", "b": "B"}, lambda *_: False, lambda *_: False
    )

    assert [c.source_fact_ids for c in actions.creates] == [["a", "b"]]
    assert actions.updates == []
