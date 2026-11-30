"""Consolidation: two repeats of one thing become one summary, originals stay.

No network, no model, no database: the LLM is a fake that answers in the shape
the vendored schema expects, and the store and index are the in-memory ones.
"""

from __future__ import annotations

import ast
import asyncio
import re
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
    consolidate_facts,
)
from app.modules.weftmem.adapters.consolidator import (
    AGGREGATE_PREDICATE,
    FactConsolidator,
    candidate_blocks,
)
from app.modules.weftmem.engine import WeftMemEngine
from app.modules.weftmem.lexical_index import InMemoryLexicalIndex
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import (
    Channel,
    Fact,
    FactKind,
    FactStatus,
    ItemType,
    RecallQuery,
    Scope,
)

if TYPE_CHECKING:
    from collections.abc import Callable

SCOPE = Scope(org_id="org", user_id="user")
NOW = datetime(2026, 11, 30, 9, 0, tzinfo=UTC)
WALK_1 = datetime(2022, 10, 25, tzinfo=UTC)
WALK_2 = datetime(2023, 1, 3, tzinfo=UTC)


def _fact(
    fact_id: str,
    text: str,
    entities: tuple[str, ...],
    *,
    valid_from: datetime | None = None,
    turns: tuple[str, ...] = ("t1",),
    scope: Scope = SCOPE,
) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        entities=entities,
        valid_from=valid_from,
        created_at=NOW,
        source_turn_ids=turns,
    )


def _walk_facts() -> list[Fact]:
    return [
        _fact(
            "walk-1",
            "Nate took his turtles out for a walk | When: 2022-10-25",
            ("Nate", "turtles"),
            valid_from=WALK_1,
            turns=("t1", "t2"),
        ),
        _fact(
            "walk-2",
            "Nate took his turtles for a walk in the park again | When: 2023-01-03",
            ("nate", "Turtles", "park"),
            valid_from=WALK_2,
            turns=("t2", "t9"),
        ),
    ]


class _FakeLLM:
    """Answers the consolidation prompt without a model.

    `groups` lists, per call, the aliases (F1, F2, ...) the fake declares to be
    repeats of one another; the first one carries the sentence.
    """

    def __init__(
        self,
        groups: list[list[str]] | None = None,
        sentence: str = "Nate took his turtles for a walk twice.",
        *,
        fail_when: Callable[[str], bool] | None = None,
    ) -> None:
        self.calls = 0
        self.prompts: list[str] = []
        self._groups = groups if groups is not None else [["F1", "F2"]]
        self._sentence = sentence
        self._fail_when = fail_when

    async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401 - mirrors the port
        self.calls += 1
        user = str(kwargs["messages"][1]["content"])
        self.prompts.append(user)
        if self._fail_when is not None and self._fail_when(user):
            raise RuntimeError("model unavailable")
        aliases = re.findall(r"^\[(F\d+)\]", user, flags=re.MULTILINE)
        first_of = {a: g[0] for g in self._groups for a in g}
        entries: list[dict[str, Any]] = []
        for alias in aliases:
            head = first_of.get(alias)
            entries.append(
                {
                    "fact_id": alias,
                    "about": "Nate's turtles",
                    "kind": "lasting",
                    "existing": [],
                    "adds": "yes" if head == alias else "no",
                    "new": [self._sentence] if head == alias else [],
                    "same_as_fact": head if head not in (None, alias) else None,
                }
            )
        return SimpleNamespace(content={"facts": entries, "deletes": []})


def test_two_repeats_become_one_summary_and_the_originals_stay() -> None:
    async def scenario() -> tuple[list[Fact], WeftMemEngine]:
        originals = _walk_facts()
        engine = WeftMemEngine(
            InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
        )
        await engine.write_facts(originals)
        summaries = await FactConsolidator(_FakeLLM(), now=NOW).consolidate(originals)
        await engine.write_facts(summaries)
        return summaries, engine

    summaries, engine = asyncio.run(scenario())

    assert len(summaries) == 1
    summary = summaries[0]
    assert "twice" in summary.text
    assert summary.predicate == AGGREGATE_PREDICATE
    # Entities merge without duplicating by case, and the earliest source's
    # spelling wins ("nate"/"Turtles" in the later fact do not replace it).
    assert summary.entities == ("Nate", "turtles", "park")
    # The window spans every source; the sources' turns are a union in order.
    assert summary.valid_from == WALK_1
    assert summary.valid_to == WALK_2
    assert summary.source_turn_ids == ("t1", "t2", "t9")
    assert summary.status is FactStatus.ACTIVE
    assert summary.superseded_by is None

    async def recall() -> set[str]:
        result = await engine.recall(
            RecallQuery(query="Nate turtles walk", scope=SCOPE, max_tokens=4000)
        )
        return {h.item_id for h in result.hits if h.item_type is ItemType.FACT}

    found = asyncio.run(recall())
    # Both originals are still recallable next to the summary.
    assert {"walk-1", "walk-2", summary.fact_id} <= found


def test_originals_are_stored_untouched() -> None:
    async def scenario() -> list[Fact]:
        store = InMemoryMemoryStore()
        engine = WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})
        originals = _walk_facts()
        await engine.write_facts(originals)
        await engine.write_facts(
            await FactConsolidator(_FakeLLM(), now=NOW).consolidate(originals)
        )
        return await store.get_facts(SCOPE, ["walk-1", "walk-2"])

    stored = asyncio.run(scenario())

    assert {f.fact_id: (f.status, f.superseded_by, f.valid_to) for f in stored} == {
        "walk-1": (FactStatus.ACTIVE, None, None),
        "walk-2": (FactStatus.ACTIVE, None, None),
    }


def test_the_summary_id_is_deterministic() -> None:
    async def run_once() -> str:
        out = await FactConsolidator(_FakeLLM(), now=NOW).consolidate(_walk_facts())
        return out[0].fact_id

    first = asyncio.run(run_once())
    # Input order must not matter: the id names the group, not the sequence.
    async def reversed_input() -> str:
        out = await FactConsolidator(_FakeLLM(), now=NOW).consolidate(
            list(reversed(_walk_facts()))
        )
        return out[0].fact_id

    assert asyncio.run(reversed_input()) == first
    assert asyncio.run(run_once()) == first


def test_no_shared_entity_means_no_model_call() -> None:
    facts = [
        _fact("a", "Joanna likes tea", ("Joanna", "tea")),
        _fact("b", "Nate likes coffee", ("Nate", "coffee")),
    ]
    llm = _FakeLLM()

    out = asyncio.run(FactConsolidator(llm, now=NOW).consolidate(facts))

    assert out == []
    assert llm.calls == 0


def test_an_entity_everyone_mentions_is_not_a_block() -> None:
    facts = [
        _fact(f"f{i}", f"Joanna did thing {i}", ("Joanna", f"thing{i}"))
        for i in range(6)
    ]

    assert len(candidate_blocks(facts, max_size=5)) == 0
    assert len(candidate_blocks(facts, max_size=6)) == 1


def test_a_model_that_cites_one_fact_makes_no_group() -> None:
    llm = _FakeLLM(groups=[["F1"]])

    out = asyncio.run(FactConsolidator(llm, now=NOW).consolidate(_walk_facts()))

    assert out == []
    assert llm.calls == 1


def test_a_cited_id_from_outside_the_block_is_ignored() -> None:
    class _Inventor(_FakeLLM):
        async def call(self, **kwargs: Any) -> Any:  # noqa: ANN401
            reply = await super().call(**kwargs)
            reply.content["facts"][1]["same_as_fact"] = "F99"
            return reply

    out = asyncio.run(
        FactConsolidator(_Inventor(), now=NOW).consolidate(_walk_facts())
    )

    # F2 no longer points at F1 and F99 is not in the block: nothing to fold.
    assert out == []


def test_summaries_are_not_summarised_again() -> None:
    async def scenario() -> tuple[int, int]:
        llm = _FakeLLM()
        consolidator = FactConsolidator(llm, now=NOW)
        first = await consolidator.consolidate(_walk_facts())
        again = await consolidator.consolidate([*_walk_facts(), *first])
        return len(first), len(again)

    first, again = asyncio.run(scenario())

    assert first == 1
    # The second pass sees the same two sources and the summary, which it skips,
    # so it yields the same single summary rather than a summary of summaries.
    assert again == 1


def test_one_failing_block_does_not_cost_the_others() -> None:
    facts = [
        *_walk_facts(),
        _fact("c1", "Joanna wrote a script", ("Joanna", "script"), valid_from=WALK_1),
        _fact("c2", "Joanna rewrote her script", ("Joanna", "script"), valid_from=WALK_2),
    ]
    llm = _FakeLLM(fail_when=lambda prompt: "script" in prompt)

    out = asyncio.run(FactConsolidator(llm, now=NOW).consolidate(facts))

    assert len(out) == 1
    assert "turtles" in out[0].text.lower() or "Nate" in out[0].text


def test_every_block_failing_raises() -> None:
    llm = _FakeLLM(fail_when=lambda _prompt: True)

    with pytest.raises(RuntimeError, match="model unavailable"):
        asyncio.run(FactConsolidator(llm, now=NOW).consolidate(_walk_facts()))


def test_mixed_scopes_are_refused() -> None:
    other = Scope(org_id="org", user_id="someone-else")
    facts = [*_walk_facts()[:1], _fact("x", "Nate again", ("Nate",), scope=other)]

    with pytest.raises(ValueError, match="share a scope"):
        asyncio.run(FactConsolidator(_FakeLLM(), now=NOW).consolidate(facts))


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


def test_off_does_not_call_the_model(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv(CONSOLIDATE_ENV_VAR, raising=False)
    llm = _FakeLLM()
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )

    written = asyncio.run(consolidate_facts(engine, llm, _walk_facts()))  # type: ignore[arg-type]

    assert written == 0
    assert llm.calls == 0


def test_on_writes_the_summary_beside_the_originals(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")

    async def scenario() -> tuple[int, int]:
        store = InMemoryMemoryStore()
        engine = WeftMemEngine(store, {Channel.LEXICAL: InMemoryLexicalIndex()})
        originals = _walk_facts()
        await engine.write_facts(originals)
        written = await consolidate_facts(engine, _FakeLLM(), originals)  # type: ignore[arg-type]
        result = await engine.recall(
            RecallQuery(query="turtles walk twice", scope=SCOPE, max_tokens=4000)
        )
        facts = [h for h in result.hits if h.item_type is ItemType.FACT]
        return written, len(facts)

    written, recalled = asyncio.run(scenario())

    assert written == 1
    assert recalled == 3


def test_a_failing_model_never_raises_out_of_the_call_site(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setenv(CONSOLIDATE_ENV_VAR, "on")
    caplog.set_level("WARNING", logger=weftmem_wiring.logger.name)
    engine = WeftMemEngine(
        InMemoryMemoryStore(), {Channel.LEXICAL: InMemoryLexicalIndex()}
    )
    llm = _FakeLLM(fail_when=lambda _prompt: True)

    written = asyncio.run(consolidate_facts(engine, llm, _walk_facts()))  # type: ignore[arg-type]

    assert written == 0
    assert any("consolidation skipped" in r.getMessage() for r in caplog.records)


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
