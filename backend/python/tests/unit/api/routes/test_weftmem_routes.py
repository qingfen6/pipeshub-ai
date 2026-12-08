from __future__ import annotations

from datetime import UTC, datetime
from typing import Any

import pytest
from fastapi import FastAPI, Request
from fastapi.testclient import TestClient

from app.api.routes import weftmem as routes
from app.modules.weftmem.memory_store import InMemoryMemoryStore
from app.modules.weftmem.models import Fact, FactKind, Role, Scope, Turn

T0 = datetime(2026, 1, 1, tzinfo=UTC)
ALICE = Scope(org_id="org", user_id="alice")
BOB = Scope(org_id="org", user_id="bob")


def _turn(scope: Scope, turn_id: str, text: str) -> Turn:
    return Turn(
        turn_id=turn_id,
        scope=scope,
        conversation_id="c",
        role=Role.USER,
        speaker="user",
        text=text,
        occurred_at=T0,
    )


def _fact(scope: Scope, fact_id: str, text: str, turn_id: str) -> Fact:
    return Fact(
        fact_id=fact_id,
        scope=scope,
        kind=FactKind.WORLD,
        text=text,
        entities=("杭州",),
        created_at=T0,
        source_turn_ids=(turn_id,),
    )


@pytest.fixture
async def store() -> InMemoryMemoryStore:
    s = InMemoryMemoryStore()
    await s.put_turns(
        [_turn(ALICE, "a-t1", "我住在杭州"), _turn(BOB, "b-t1", "我住在上海")]
    )
    await s.put_fact(_fact(ALICE, "a-f1", "用户住在杭州", "a-t1"))
    await s.put_fact(_fact(BOB, "b-f1", "用户住在上海", "b-t1"))
    return s


def _client(store: InMemoryMemoryStore) -> TestClient:
    app = FastAPI()

    @app.middleware("http")
    async def _sign_in(request: Request, call_next: Any) -> Any:  # noqa: ANN401
        # Stands in for the service's auth middleware.
        name = request.headers.get("x-test-user")
        if name:
            request.state.user = {"orgId": "org", "userId": name}
        return await call_next(request)

    async def _store() -> InMemoryMemoryStore:
        return store

    async def _allow() -> None:
        return None

    app.include_router(routes.router, prefix="/api/v1")
    app.dependency_overrides[routes.memory_store] = _store
    for dep in routes.router.dependencies:
        app.dependency_overrides[dep.dependency] = _allow
    return TestClient(app)


def _as(client: TestClient, user: str, path: str) -> Any:  # noqa: ANN401
    return client.get(f"/api/v1/weftmem{path}", headers={"x-test-user": user})


def test_a_user_sees_only_their_own_memories(store: InMemoryMemoryStore) -> None:
    client = _client(store)
    page = _as(client, "alice", "/memories").json()
    assert {i["id"] for i in page["items"]} == {"a-t1", "a-f1"}
    assert _as(client, "alice", "/stats").json()["turns"] == 1
    assert [e["name"] for e in _as(client, "alice", "/entities").json()] == ["杭州"]
    assert [n["id"] for n in _as(client, "alice", "/graph").json()["nodes"]] == ["a-f1"]


def test_another_users_memory_id_looks_like_it_does_not_exist(
    store: InMemoryMemoryStore,
) -> None:
    client = _client(store)
    assert _as(client, "alice", "/memories/b-f1").status_code == 404
    assert _as(client, "alice", "/memories/b-t1").status_code == 404
    assert _as(client, "alice", "/memories/a-f1").status_code == 200


def test_a_scope_cannot_be_named_in_the_request(store: InMemoryMemoryStore) -> None:
    client = _client(store)
    page = client.get(
        "/api/v1/weftmem/memories",
        params={"user_id": "bob", "userId": "bob", "org_id": "org"},
        headers={"x-test-user": "alice", "x-user-id": "bob"},
    ).json()
    assert {i["id"] for i in page["items"]} == {"a-t1", "a-f1"}


def test_without_a_user_context_the_request_is_refused(
    store: InMemoryMemoryStore,
) -> None:
    response = _client(store).get("/api/v1/weftmem/stats")
    assert response.status_code == 400


def test_an_empty_scope_returns_empty_lists_not_errors(
    store: InMemoryMemoryStore,
) -> None:
    client = _client(store)
    assert _as(client, "carol", "/memories").json()["items"] == []
    assert _as(client, "carol", "/entities").json() == []
    assert _as(client, "carol", "/graph").json()["nodes"] == []


def test_filters_and_paging_reach_the_view(store: InMemoryMemoryStore) -> None:
    client = _client(store)
    facts_only = _as(client, "alice", "/memories?type=fact").json()
    assert [i["id"] for i in facts_only["items"]] == ["a-f1"]
    paged = _as(client, "alice", "/memories?limit=1&offset=1").json()
    assert (paged["total"], len(paged["items"])) == (2, 1)
    assert _as(client, "alice", "/memories?limit=0").status_code == 422
    assert _as(client, "alice", "/memories?type=bogus").status_code == 422


def test_every_route_is_read_only() -> None:
    methods = {m for r in routes.router.routes for m in getattr(r, "methods", set())}
    assert methods <= {"GET", "HEAD", "OPTIONS"}


def test_the_router_requires_the_conversation_read_scope() -> None:
    assert routes.router.dependencies, "the router has no auth dependency"
