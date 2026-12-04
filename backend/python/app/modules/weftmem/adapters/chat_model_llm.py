"""Hindsight's `LLMInterface` over the chat model PipesHub already runs.

`hindsight_llm.OpenAICompatLLM` needs a base URL and a key, which is right for
an evaluation harness but not for the product: a deployment configures its model
once, as a LangChain chat model, and that model may be any provider. This
adapter lets the vendored extraction and consolidation use that model, so memory
needs no second credential and follows whatever the deployment is configured to
use.

Structured output goes through the host's own
`invoke_with_structured_output_and_reflection`, which knows each provider's way
of enforcing a schema and re-asks on a reply that does not fit. A call with
`skip_validation=True` is the one Hindsight's extraction makes: it wants the
model's raw JSON and validates it itself, leniently (a bare list of facts, drifted
key names and a corrective re-ask are all handled there), so that call asks the
provider for the schema but does not reject what comes back. Per-call
`temperature` and `max_completion_tokens` cannot be applied to a model that is
already built, so they are ignored; the deployment's settings for that model
apply.
"""

from __future__ import annotations

import asyncio
from typing import TYPE_CHECKING, Any, cast, override

from app.modules.weftmem.vendor.hindsight.llm_interface import LLMInterface
from app.modules.weftmem.vendor.hindsight.llm_wrapper import parse_llm_json
from app.modules.weftmem.vendor.hindsight.response_models import (
    LLMCallResult,
    TokenUsage,
)

if TYPE_CHECKING:
    from collections.abc import Awaitable, Callable
    from contextlib import AbstractAsyncContextManager

__all__ = ["ChatModelLLM"]

_CALL_TIMEOUT_S = 120.0
#: Re-asks the host makes after a reply that does not fit the schema. The
#: extraction code has its own outer retry, so this stays small.
_REFLECTIONS = 1


class ChatModelLLM(LLMInterface):
    def __init__(
        self,
        chat_model: Any,  # noqa: ANN401 - a LangChain BaseChatModel, which the host leaves untyped
        *,
        model: str = "chat-model",
        timeout: float = _CALL_TIMEOUT_S,
    ) -> None:
        super().__init__(
            provider="langchain", api_key="", base_url="", model=model, timeout=timeout
        )
        self._chat_model = chat_model
        self._timeout = timeout

    @override
    async def supports_batch_api(self) -> bool:
        return False

    @override
    def supports_vision(self) -> bool | None:
        return False

    @override
    def supports_prompt_caching(self) -> bool:
        return False

    @override
    async def cleanup(self) -> None:
        # The chat model belongs to the request that built it; closing it here
        # would pull it from under the chat.
        return None

    @override
    async def verify_connection(self) -> None:
        reply = await asyncio.wait_for(
            self._chat_model.ainvoke(_messages([{"role": "user", "content": "ping"}])),
            self._timeout,
        )
        if not _text_of(reply.content):
            raise RuntimeError("the model answered with nothing")

    @override
    async def call(
        self,
        messages: list[dict[str, str]],
        response_format: Any | None = None,
        max_completion_tokens: int | None = None,
        temperature: float | None = None,
        scope: str = "memory",
        max_retries: int = 10,
        initial_backoff: float = 1.0,
        max_backoff: float = 60.0,
        skip_validation: bool = False,
        strict_schema: bool = False,
        cached_prefix: str | None = None,
        attempt_context: Callable[[], AbstractAsyncContextManager[None]] | None = None,
        **kwargs: Any,
    ) -> LLMCallResult:
        # The retry budget, backoff, schema strictness and per-call sampling are
        # the host's for a model it built; extras are ignored rather than
        # rejected because the vendored call sites pass provider keywords.
        del (
            max_completion_tokens,
            temperature,
            scope,
            max_retries,
            initial_backoff,
            max_backoff,
            strict_schema,
            cached_prefix,
            attempt_context,
            kwargs,
        )
        chat_messages = _messages(messages)
        if response_format is None or not hasattr(response_format, "model_dump"):
            reply = await asyncio.wait_for(
                self._chat_model.ainvoke(chat_messages), self._timeout
            )
            return LLMCallResult(content=_text_of(reply.content), usage=TokenUsage())

        if skip_validation:
            return await self._call_raw(chat_messages, response_format)

        # Imported here: the host module pulls in the whole answer pipeline, and
        # an adapter that is only constructed for a real chat should not pay it
        # at import time.
        from app.utils import streaming

        invoke = cast(
            "Callable[..., Awaitable[Any]]",
            streaming.invoke_with_structured_output_and_reflection,  # pyright: ignore[reportUnknownMemberType]
        )
        parsed = await invoke(
            self._chat_model,
            chat_messages,
            response_format,
            max_retries=_REFLECTIONS,
            enable_opik_tracing=False,
            call_timeout=self._timeout,
            raise_call_errors=True,
        )
        if parsed is None:
            raise RuntimeError("the model's reply did not fit the requested schema")
        return LLMCallResult(content=parsed, usage=TokenUsage())

    async def _call_raw(self, chat_messages: list[Any], schema: Any) -> LLMCallResult:  # noqa: ANN401
        """The model's reply as raw JSON, with the schema asked for but not enforced.

        Goes through the host's LLM gateway (its concurrency cap, circuit breaker,
        timeout and 429 retries) like every other structured call. The schema is
        handed over as a JSON Schema dict, not as the pydantic class: with the
        class, the provider SDK validates the reply against it while the call is
        still running and raises on a bare list of facts, before `include_raw` can
        return anything. With a dict the provider still constrains the output to
        the schema and nothing validates it here.
        """
        from app.services.llm_gateway.gateway import provider_key
        from app.utils import streaming
        from app.utils.opik import get_llm_invoke_config

        structured = streaming._apply_structured_output(  # pyright: ignore[reportPrivateUsage]
            self._chat_model, schema=schema.model_json_schema(), include_raw=True
        )
        throttled = cast(
            "Callable[..., Awaitable[Any]]",
            streaming._ainvoke_throttled,  # pyright: ignore[reportPrivateUsage, reportUnknownMemberType]
        )
        reply = await throttled(
            structured,
            chat_messages,
            get_llm_invoke_config(self._chat_model, include_opik=False),
            provider=provider_key(self._chat_model),
            call_timeout=self._timeout,
        )
        return _raw_result(reply)


def _raw_result(reply: object) -> LLMCallResult:
    """Raw JSON out of a structured reply: the `include_raw` envelope, or the bare
    message a model without structured output returns."""
    from app.utils import streaming

    message: Any
    parsed: Any = None
    if isinstance(reply, dict) and "raw" in reply:
        envelope = cast("dict[str, Any]", reply)
        message = envelope["raw"]
        parsed = envelope.get("parsed")
    else:
        message = cast("Any", reply)
    usage = _usage_of(message)
    if parsed is not None:
        # The provider's own parser read it: nothing to repair. With a schema dict
        # that is whatever JSON the model sent, a bare list included.
        dump: Any = getattr(parsed, "model_dump", None)
        content: Any = dump(mode="json") if callable(dump) else parsed
        return LLMCallResult(content=content, usage=usage)
    body: Any = message.content
    text = streaming.cleanup_content(_text_of(body))
    if not text:
        # Tool-calling providers put the JSON in the call's arguments, not the text.
        calls: Any = getattr(message, "tool_calls", None)
        if calls:
            return LLMCallResult(content=calls[0]["args"], usage=usage)
    return LLMCallResult(content=parse_llm_json(text), usage=usage)


def _usage_of(message: Any) -> TokenUsage:  # noqa: ANN401
    reported: Any = getattr(message, "usage_metadata", None) or {}
    prompt = int(reported.get("input_tokens", 0))
    completion = int(reported.get("output_tokens", 0))
    return TokenUsage(
        input_tokens=prompt, output_tokens=completion, total_tokens=prompt + completion
    )


def _messages(messages: list[dict[str, str]]) -> list[Any]:
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

    kinds: dict[str, Any] = {
        "system": SystemMessage,
        "assistant": AIMessage,
        "user": HumanMessage,
    }
    return [
        kinds.get(message["role"], HumanMessage)(content=_text_of(message["content"]))
        for message in messages
    ]


def _text_of(content: object) -> str:
    """A reply's text: a string, or the text blocks of a multi-part reply."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:  # pyright: ignore[reportUnknownVariableType]
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                text = block.get("text")  # pyright: ignore[reportUnknownMemberType, reportUnknownVariableType]
                if isinstance(text, str):
                    parts.append(text)
        return "".join(parts)
    return ""
