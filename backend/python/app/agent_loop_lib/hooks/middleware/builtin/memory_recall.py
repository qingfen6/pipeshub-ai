"""PRE_MODEL layer: show the memory recalled for this run.

A long-term memory provider recalls once per run, before the first turn,
and stores the rendered text in ``MEMORY_NOTE``. This layer puts that text on
every model call as an injected user message directly before the current
request. It is never added to the run's history, so:

- no compaction layer can summarise it away or fold it into stored history;
- every call of the run sends it at the same position with the same text, so
  the history prefix before it stays byte-identical for prompt caching.

It runs after every compaction layer, so they never see it, and fits it into
the room they left. A note that does not fit is dropped for that call
(logged), never trimmed or forced in: missing memory degrades an answer,
while a request over the window fails it. Sub-agent calls are skipped; the
parent already saw the memory and passes on what the child needs.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.agent_loop_lib.context.protection import current_request_index
from app.agent_loop_lib.core.messages import UserMessage
from app.agent_loop_lib.core.scope import StateSlot
from app.agent_loop_lib.core.tokens import count_message_tokens, count_tokens

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable

    from app.agent_loop_lib.core.types import Message
    from app.agent_loop_lib.hooks.middleware.context import ModelCallContext

logger = logging.getLogger(__name__)

LAYER = "memory_recall"

#: Rendered memory for the current run; None or empty means nothing to show.
#: Not inherited: a child run gets its own scope and is skipped anyway.
MEMORY_NOTE: StateSlot[str | None] = StateSlot(
    key="context.memory_note", default_factory=lambda: None
)


def shape_memory_recall() -> Callable[
    [ModelCallContext, Callable[[], Awaitable[None]]], Awaitable[None]
]:
    """PRE_MODEL middleware; see the module docstring."""

    async def _middleware(
        ctx: ModelCallContext, next_fn: Callable[[], Awaitable[None]]
    ) -> None:
        if ctx.scope is not None and not ctx.is_child_run:
            note = ctx.scope.run.get(MEMORY_NOTE)
            if note:
                ctx.messages = _with_note(ctx, note)
        await next_fn()

    return _middleware


def _with_note(ctx: ModelCallContext, note: str) -> list[Message]:
    messages = ctx.messages
    index = current_request_index(messages)
    if index is None:
        return messages
    message = UserMessage(content=note, injected=True)
    room = ctx.budget.effective_max_tokens - count_tokens(messages)
    cost = count_message_tokens(message)
    if cost > room:
        logger.warning(
            "memory_recall: note of %d tokens skipped, %d tokens of room "
            "(run=%s, turn=%d)",
            cost,
            room,
            ctx.run_id,
            ctx.turn_index,
        )
        return messages
    return [*messages[:index], message, *messages[index:]]


__all__ = ["LAYER", "MEMORY_NOTE", "shape_memory_recall"]
