"""Read-only view of what WeftMem has stored for the signed-in user.

Mounted at ``/api/v1/weftmem``. The shapes follow the Hindsight control plane's
bank pages (see ``app.modules.weftmem.browse``). Three rules hold for every
route:

* The scope is the caller's own ``(orgId, userId)`` from the verified token.
  No parameter, header or body can name another one, so there is no way to ask
  for someone else's memory.
* Nothing is written or deleted.
* When memory is switched off for this deployment the routes answer 404 rather
  than showing an empty list that looks like "nothing was remembered".
"""

from __future__ import annotations

from typing import Annotated, Any

from fastapi import APIRouter, Depends, HTTPException, Query, Request

from app.agents.agent_loop.context import AgentContext
from app.agents.agent_loop.weftmem_wiring import engine_for, weftmem_enabled
from app.api.middlewares.auth import require_scopes
from app.config.constants.service import OAuthScopes
from app.modules.weftmem import browse
from app.modules.weftmem.browse import (
    MAX_GRAPH_NODES,
    MAX_PAGE_SIZE,
    BankStats,
    EntityItem,
    GraphData,
    MemoryDetail,
    MemoryPage,
    MemoryType,
    StatusFilter,
)
from app.modules.weftmem.models import Fact, Scope, Turn
from app.modules.weftmem.ports import MemoryStore

router = APIRouter(
    prefix="/weftmem",
    tags=["weftmem"],
    dependencies=[Depends(require_scopes(OAuthScopes.CONVERSATION_READ))],
)


def caller_scope(request: Request) -> Scope:
    """The signed-in user's own scope, from the verified token only."""
    user: Any = getattr(request.state, "user", None) or {}
    org_id = user.get("orgId")
    user_id = user.get("userId")
    if not org_id or not user_id:
        raise HTTPException(status_code=400, detail="Missing user context")
    return Scope(org_id=str(org_id), user_id=str(user_id))


async def memory_store(request: Request) -> MemoryStore:
    """The store chat writes to. Overridden in tests."""
    if not weftmem_enabled():
        raise HTTPException(status_code=404, detail="WeftMem is not enabled")
    container = request.app.container
    user: Any = getattr(request.state, "user", None) or {}
    context = AgentContext(
        org_id=str(user.get("orgId", "")),
        user_id=str(user.get("userId", "")),
        user_email="",
        config_service=container.config_service(),
        logger=container.logger(),
    )
    return (await engine_for(context)).store


async def _owned(request: Request, store: MemoryStore) -> tuple[list[Turn], list[Fact]]:
    return await store.owned(caller_scope(request))


Store = Annotated[MemoryStore, Depends(memory_store)]


@router.get("/stats", response_model=BankStats)
async def get_stats(request: Request, store: Store) -> BankStats:
    turns, facts = await _owned(request, store)
    return browse.stats(turns, facts)


@router.get("/memories", response_model=MemoryPage)
async def list_memories(
    request: Request,
    store: Store,
    type: Annotated[list[MemoryType] | None, Query()] = None,  # noqa: A002
    speaker: str | None = None,
    entity: str | None = None,
    q: Annotated[str | None, Query(max_length=200)] = None,
    status: StatusFilter = StatusFilter.CURRENT,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = 50,
    offset: Annotated[int, Query(ge=0)] = 0,
) -> MemoryPage:
    turns, facts = await _owned(request, store)
    return browse.memories(
        turns,
        facts,
        types=type,
        speaker=speaker,
        entity=entity,
        query=q,
        status=status,
        limit=limit,
        offset=offset,
    )


@router.get("/memories/{memory_id}", response_model=MemoryDetail)
async def get_memory(memory_id: str, request: Request, store: Store) -> MemoryDetail:
    turns, facts = await _owned(request, store)
    found = browse.detail(memory_id, turns, facts)
    if found is None:
        raise HTTPException(status_code=404, detail="Memory not found")
    return found


@router.get("/entities", response_model=list[EntityItem])
async def list_entities(
    request: Request,
    store: Store,
    q: Annotated[str | None, Query(max_length=200)] = None,
    limit: Annotated[int, Query(ge=1, le=MAX_PAGE_SIZE)] = 100,
) -> list[EntityItem]:
    _, facts = await _owned(request, store)
    return browse.entities(facts, query=q)[:limit]


@router.get("/graph", response_model=GraphData)
async def get_graph(
    request: Request,
    store: Store,
    limit: Annotated[int, Query(ge=1, le=MAX_GRAPH_NODES)] = MAX_GRAPH_NODES,
) -> GraphData:
    _, facts = await _owned(request, store)
    return browse.graph(facts, max_nodes=limit)
