"""Hindsight's LLM interface over a LangChain chat model.

No provider is called: the chat model is a stub and the host's structured-output
helper is replaced, because what is under test is the translation between the
two interfaces, not either side.
"""

from __future__ import annotations

from types import SimpleNamespace
from typing import Any

import pytest
from pydantic import BaseModel

from app.modules.weftmem.adapters.chat_model_llm import ChatModelLLM
from app.utils import streaming


class _Facts(BaseModel):
    facts: list[str]


class _Chat:
    def __init__(self, reply: Any) -> None:  # noqa: ANN401
        super().__init__()
        self.reply = reply
        self.sent: list[Any] = []

    async def ainvoke(self, messages: list[Any]) -> Any:  # noqa: ANN401
        self.sent.append(messages)
        return SimpleNamespace(content=self.reply)


MESSAGES = [
    {"role": "system", "content": "extract"},
    {"role": "user", "content": "hello"},
    {"role": "assistant", "content": "hi"},
]


async def test_plain_text_goes_through_as_chat_messages() -> None:
    chat = _Chat("ok")
    result = await ChatModelLLM(chat).call(messages=MESSAGES)

    assert result.content == "ok"
    kinds = [type(m).__name__ for m in chat.sent[0]]
    assert kinds == ["SystemMessage", "HumanMessage", "AIMessage"]
    assert [m.content for m in chat.sent[0]] == ["extract", "hello", "hi"]


async def test_a_multi_part_reply_is_flattened_to_its_text() -> None:
    chat = _Chat([{"type": "text", "text": "one "}, "two", {"type": "image"}])
    result = await ChatModelLLM(chat).call(messages=MESSAGES)
    assert result.content == "one two"


async def test_a_schema_goes_through_the_hosts_structured_output(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    seen: dict[str, Any] = {}

    async def fake(llm: Any, messages: list[Any], schema: type, **kwargs: Any) -> Any:  # noqa: ANN401
        seen.update(llm=llm, schema=schema, kwargs=kwargs, count=len(messages))
        return _Facts(facts=["Nate has turtles"])

    monkeypatch.setattr(streaming, "invoke_with_structured_output_and_reflection", fake)
    chat = _Chat("unused")
    llm = ChatModelLLM(chat)

    validated = await llm.call(messages=MESSAGES, response_format=_Facts)

    assert isinstance(validated.content, _Facts)
    assert seen["llm"] is chat
    assert seen["schema"] is _Facts
    assert seen["count"] == 3
    assert seen["kwargs"]["raise_call_errors"] is True
    assert chat.sent == []


def _stub_gateway(monkeypatch: pytest.MonkeyPatch, reply: Any) -> dict[str, Any]:  # noqa: ANN401
    """Replace the host's structured wrapper and gateway call, so a test decides
    what the provider sent back."""
    seen: dict[str, Any] = {}

    def wrap(llm: Any, schema: type, *, include_raw: bool = False) -> Any:  # noqa: ANN401
        seen.update(schema=schema, include_raw=include_raw)
        return llm

    async def throttled(runnable: Any, messages: list[Any], *args: Any, **kwargs: Any) -> Any:  # noqa: ANN401
        seen.update(messages=len(messages), kwargs=kwargs)
        return reply

    monkeypatch.setattr(streaming, "_apply_structured_output", wrap)
    monkeypatch.setattr(streaming, "_ainvoke_throttled", throttled)
    return seen


async def test_a_bare_list_of_facts_comes_back_as_it_was_sent(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    # What the model actually did: answered with the facts array and no wrapper
    # object. The provider's parser rejects that; Hindsight's extraction accepts it.
    message = SimpleNamespace(
        content='[{"what": "Jon lost his job"}]',
        usage_metadata={"input_tokens": 11, "output_tokens": 4},
    )
    reply = {"raw": message, "parsed": None, "parsing_error": ValueError("not an object")}
    seen = _stub_gateway(monkeypatch, reply)

    result = await ChatModelLLM(_Chat("unused")).call(
        messages=MESSAGES, response_format=_Facts, skip_validation=True
    )

    assert result.content == [{"what": "Jon lost his job"}]
    assert (result.usage.input_tokens, result.usage.output_tokens) == (11, 4)
    # A JSON Schema dict, not the class: the provider SDK validates against a
    # class mid-call and would raise on the very reply this test is about.
    assert seen["schema"] == _Facts.model_json_schema()
    assert seen["include_raw"] is True
    assert seen["messages"] == 3


async def test_a_list_the_providers_parser_read_is_not_rejected(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "raw": SimpleNamespace(content="[]", usage_metadata=None),
        "parsed": [{"what": "Jon lost his job"}],
        "parsing_error": None,
    }
    _ = _stub_gateway(monkeypatch, reply)

    result = await ChatModelLLM(_Chat("unused")).call(
        messages=MESSAGES, response_format=_Facts, skip_validation=True
    )

    assert result.content == [{"what": "Jon lost his job"}]


async def test_a_reply_the_provider_parsed_is_returned_as_json(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    reply = {
        "raw": SimpleNamespace(content="{}", usage_metadata=None),
        "parsed": _Facts(facts=["Nate has turtles"]),
        "parsing_error": None,
    }
    _ = _stub_gateway(monkeypatch, reply)

    result = await ChatModelLLM(_Chat("unused")).call(
        messages=MESSAGES, response_format=_Facts, skip_validation=True
    )

    assert result.content == {"facts": ["Nate has turtles"]}


async def test_a_raw_reply_may_be_fenced_and_preceded_by_thinking(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    text = '<think>the user wants facts</think>\n```json\n{"facts": []}\n```'
    reply = SimpleNamespace(content=text, usage_metadata=None)  # no structured output
    _ = _stub_gateway(monkeypatch, reply)

    result = await ChatModelLLM(_Chat("unused")).call(
        messages=MESSAGES, response_format=_Facts, skip_validation=True
    )

    assert result.content == {"facts": []}


async def test_a_tool_calling_provider_returns_its_arguments(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    message = SimpleNamespace(
        content="", usage_metadata=None, tool_calls=[{"args": {"facts": ["a"]}}]
    )
    _ = _stub_gateway(monkeypatch, {"raw": message, "parsed": None})

    result = await ChatModelLLM(_Chat("unused")).call(
        messages=MESSAGES, response_format=_Facts, skip_validation=True
    )

    assert result.content == {"facts": ["a"]}


async def test_a_reply_that_never_fits_the_schema_raises(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake(*args: Any, **kwargs: Any) -> None:  # noqa: ANN401
        return None

    monkeypatch.setattr(streaming, "invoke_with_structured_output_and_reflection", fake)
    with pytest.raises(RuntimeError, match="schema"):
        _ = await ChatModelLLM(_Chat("x")).call(
            messages=MESSAGES, response_format=_Facts
        )


async def test_provider_keywords_the_vendored_code_passes_are_accepted() -> None:
    result = await ChatModelLLM(_Chat("ok")).call(
        messages=MESSAGES,
        temperature=0.1,
        max_completion_tokens=100,
        scope="retain_extract_facts",
        prompt_cache=object(),
        accept_reply=lambda _reply: True,
    )
    assert result.content == "ok"


async def test_it_declares_no_batch_api_vision_or_caching() -> None:
    llm = ChatModelLLM(_Chat("ok"))
    assert await llm.supports_batch_api() is False
    assert llm.supports_vision() is False
    assert llm.supports_prompt_caching() is False


async def test_verify_connection_fails_on_an_empty_answer() -> None:
    await ChatModelLLM(_Chat("pong")).verify_connection()
    with pytest.raises(RuntimeError):
        await ChatModelLLM(_Chat("")).verify_connection()
