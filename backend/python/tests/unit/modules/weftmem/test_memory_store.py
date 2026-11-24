from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Fact, FactKind, FactStatus, Role, Scope, Turn
from app.modules.weftmem.ports import OwnershipError

SCOPE = Scope(org_id="org-1", user_id="user-1")
OTHER_USER = Scope(org_id="org-1", user_id="user-2")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def turn(turn_id: str, scope: Scope = SCOPE, text: str = "hello") -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="c1",
        role=Role.USER,
        speaker="Ann",
        text=text,
        occurred_at=NOW,
    )


def fact(fact_id: str, scope: Scope = SCOPE, **overrides: object) -> Fact:
    base: dict[str, object] = {
        "fact_id": fact_id,
        "scope": scope,
        "kind": FactKind.WORLD,
        "text": f"{fact_id} text",
        "created_at": NOW,
        "source_turn_ids": ("t1",),
    }
    base.update(overrides)
    return Fact(**base)  # type: ignore[arg-type]


async def test_put_turns_is_idempotent() -> None:
    store = InMemoryMemoryStore()
    await store.put_turns([turn("t1")])
    await store.put_turns([turn("t1")])
    assert len(await store.get_turns(SCOPE, ["t1"])) == 1


async def test_reads_are_scoped() -> None:
    store = InMemoryMemoryStore()
    await store.put_turns([turn("t1")])
    await store.put_fact(fact("f1"))
    assert await store.get_turns(OTHER_USER, ["t1"]) == []
    assert await store.get_facts(OTHER_USER, ["f1"]) == []


async def test_supersede_closes_the_old_version() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1"))
    newer = fact("f2", valid_from=NOW + timedelta(days=1))
    await store.supersede(SCOPE, "f1", newer)

    stored = {f.fact_id: f for f in await store.get_facts(SCOPE, ["f1", "f2"])}
    assert stored["f1"].status is FactStatus.SUPERSEDED
    assert stored["f1"].superseded_by == "f2"
    assert stored["f1"].valid_to == NOW + timedelta(days=1)
    assert stored["f2"].status is FactStatus.ACTIVE


async def test_supersede_refuses_an_invisible_fact() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1"))
    with pytest.raises(KeyError):
        await store.supersede(OTHER_USER, "f1", fact("f2"))
    stored = {f.fact_id: f for f in await store.get_facts(SCOPE, ["f1", "f2"])}
    assert set(stored) == {"f1"}
    assert stored["f1"].status is FactStatus.ACTIVE


async def test_history_returns_versions_oldest_first() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1"))
    await store.supersede(SCOPE, "f1", fact("f2"))
    await store.supersede(SCOPE, "f2", fact("f3"))

    assert [f.fact_id for f in await store.history(SCOPE, "f3")] == ["f1", "f2"]
    assert await store.history(SCOPE, "f1") == []
    assert await store.history(OTHER_USER, "f3") == []


async def test_agent_forget_keeps_shared_and_foreign_records() -> None:
    store = InMemoryMemoryStore()
    agent_scope = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
    await store.put_turns([turn("shared"), turn("foreign", OTHER_USER)])
    await store.put_turns([turn("private", agent_scope)])
    await store.put_fact(fact("f-shared"))

    assert await store.forget(agent_scope) == (["private"], [])
    assert [t.turn_id for t in await store.get_turns(SCOPE, ["shared"])] == ["shared"]
    assert len(await store.get_turns(OTHER_USER, ["foreign"])) == 1
    assert len(await store.get_facts(SCOPE, ["f-shared"])) == 1


async def test_user_forget_cascades_to_agent_private_records() -> None:
    store = InMemoryMemoryStore()
    agent_scope = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
    await store.put_turns([turn("shared")])
    await store.put_turns([turn("private", agent_scope)])
    await store.put_turns([turn("foreign", OTHER_USER)])

    turn_ids, fact_ids = await store.forget(SCOPE)
    assert sorted(turn_ids) == ["private", "shared"]
    assert fact_ids == []
    assert len(await store.get_turns(OTHER_USER, ["foreign"])) == 1


async def test_an_id_cannot_move_to_another_scope() -> None:
    store = InMemoryMemoryStore()
    await store.put_turns([turn("t1")])
    with pytest.raises(OwnershipError):
        await store.put_turns([turn("t2", OTHER_USER), turn("t1", OTHER_USER)])
    # The batch is rejected whole: t2 was not written either.
    assert await store.get_turns(OTHER_USER, ["t1", "t2"]) == []
    await store.put_fact(fact("f1"))
    with pytest.raises(OwnershipError):
        await store.put_fact(fact("f1", OTHER_USER))


async def test_a_version_cannot_be_closed_twice() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1"))
    await store.supersede(SCOPE, "f1", fact("f2"))
    with pytest.raises(ValueError, match="already superseded"):
        await store.supersede(SCOPE, "f1", fact("f3"))


async def test_supersede_keeps_the_chain_in_one_scope() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1"))
    with pytest.raises(ValueError, match="keep the scope"):
        await store.supersede(SCOPE, "f1", fact("f2", OTHER_USER))


async def test_supersede_validates_the_closed_version() -> None:
    store = InMemoryMemoryStore()
    await store.put_fact(fact("f1", valid_from=NOW))
    # A successor that claims to start before its predecessor would close the
    # old window backwards; validation must catch it.
    with pytest.raises(ValidationError):
        await store.supersede(
            SCOPE, "f1", fact("f2", valid_from=NOW - timedelta(days=1))
        )


async def test_get_preserves_request_order() -> None:
    store = InMemoryMemoryStore()
    await store.put_turns([turn("a"), turn("b"), turn("c")])
    got = await store.get_turns(SCOPE, ["c", "a", "c"])
    assert [t.turn_id for t in got] == ["c", "a"]
