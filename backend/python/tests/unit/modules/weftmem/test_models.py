from __future__ import annotations

from datetime import UTC, datetime, timedelta

import pytest
from pydantic import ValidationError

from app.modules.weftmem.models import (
    Fact,
    FactKind,
    FactStatus,
    Scope,
    Turn,
    scope_visible,
)

SCOPE = Scope(org_id="org-1", user_id="user-1")
NOW = datetime(2026, 11, 20, 12, 0, tzinfo=UTC)


def fact(**overrides: object) -> Fact:
    base: dict[str, object] = {
        "fact_id": "f1",
        "scope": SCOPE,
        "kind": FactKind.WORLD,
        "text": "Ann lives in Oslo",
        "created_at": NOW,
        "source_turn_ids": ("t1",),
    }
    base.update(overrides)
    return Fact(**base)  # type: ignore[arg-type]


def test_naive_datetime_is_rejected() -> None:
    with pytest.raises(ValidationError):
        Turn(
            turn_id="t1",
            scope=SCOPE,
            conversation_id="c1",
            role="user",
            speaker="Ann",
            text="hi",
            occurred_at=datetime(2026, 11, 20, 12, 0),  # noqa: DTZ001 - intentional
        )


def test_superseded_fact_must_name_its_successor() -> None:
    with pytest.raises(ValidationError):
        fact(status=FactStatus.SUPERSEDED)


def test_valid_to_cannot_precede_valid_from() -> None:
    with pytest.raises(ValidationError):
        fact(valid_from=NOW, valid_to=NOW - timedelta(days=1))


def test_current_at_now_reads_active_and_conflicted() -> None:
    assert fact().current_at(None)
    assert fact(status=FactStatus.CONFLICTED).current_at(None)
    assert not fact(status=FactStatus.RETRACTED).current_at(None)
    assert not fact(
        status=FactStatus.SUPERSEDED, superseded_by="f2", valid_to=NOW
    ).current_at(None)


def test_current_at_past_moment_reads_event_time() -> None:
    old = fact(
        valid_from=NOW - timedelta(days=10),
        valid_to=NOW - timedelta(days=1),
        status=FactStatus.SUPERSEDED,
        superseded_by="f2",
    )
    assert old.current_at(NOW - timedelta(days=5))
    assert not old.current_at(NOW)
    # Before the fact was true, it is not answerable either.
    assert not old.current_at(NOW - timedelta(days=20))


def test_scope_visible_rules() -> None:
    shared = Scope(org_id="org-1", user_id="user-1")
    private = Scope(org_id="org-1", user_id="user-1", agent_id="agent-a")
    reader = Scope(org_id="org-1", user_id="user-1", agent_id="agent-b")
    assert scope_visible(shared, reader)
    assert scope_visible(private, private)
    assert not scope_visible(private, reader)
    assert not scope_visible(shared, Scope(org_id="org-1", user_id="user-2"))
    assert not scope_visible(shared, Scope(org_id="org-2", user_id="user-1"))
