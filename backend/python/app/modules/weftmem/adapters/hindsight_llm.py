"""The bridge between Hindsight's vendored extraction and our model client.

Hindsight's extraction code expects a few helpers that live in its
``llm_wrapper`` module — which is also a 2,196-line factory over a dozen
provider SDKs (Nous, xAI OAuth, ChatGPT, Vertex, LiteLLM…). We do not want that
dependency, so this module carries only what extraction actually imports:

* ``sanitize_text`` / ``sanitize_llm_output`` and ``reask_messages`` are copied
  verbatim from Hindsight's ``engine/llm_wrapper.py`` (MIT — see the NOTICE in
  ``vendor/hindsight``), so their behaviour is the behaviour the extraction code
  was written against.
* ``parse_llm_json`` is our own, standard-library only. Upstream reaches for
  ``json_repair`` to salvage broken JSON; we ask the model for a JSON object
  instead and re-ask when it is unusable (``reask_messages`` above), which keeps
  a repair dependency out of the host. The deviation is deliberate and small.
* ``AnyLLMProvider`` stands in for upstream's Union of three provider classes:
  in WeftMem there is exactly one implementation, ours.
* ``count_tokens`` / ``truncate_to_tokens`` replace upstream's ``token_encoding``
  module, which needs the compiled ``toktok`` tokenizer. Ours estimates four
  characters per token — used only to size batches and neighbour windows.
* ``OpenAICompatLLM`` implements the vendored ``LLMInterface`` on top of the
  OpenAI-compatible endpoint the rest of the project already uses.

``vendor/hindsight/retain/fact_extraction.py`` imports its five symbols from
here, and that single import line is the only change made to it.
"""

from __future__ import annotations

import asyncio
import json
import re
from dataclasses import dataclass
from typing import TYPE_CHECKING, Any, cast, override

import httpx

from app.modules.weftmem.vendor.hindsight.llm_interface import (
    LLMInterface,
    OutputTooLongError,
)
from app.modules.weftmem.vendor.hindsight.response_models import (
    LLMCallResult,
    TokenUsage,
)

if TYPE_CHECKING:
    from collections.abc import Callable
    from contextlib import AbstractAsyncContextManager

    from pydantic import BaseModel

__all__ = [
    "AnyLLMProvider",
    "OpenAICompatLLM",
    "OutputTooLongError",
    "count_tokens",
    "parse_llm_json",
    "reask_messages",
    "sanitize_llm_output",
    "sanitize_text",
    "sanitize_value",
    "truncate_to_tokens",
]

_CALL_TIMEOUT_S = 120.0
_RETRYABLE_STATUS = frozenset({408, 409, 429, 500, 502, 503, 504})
_BACKOFF_S = (1.0, 2.0, 4.0, 8.0, 16.0)

# --- copied verbatim from Hindsight engine/llm_wrapper.py -------------------
_UNSAFE_TEXT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


def sanitize_text(text: str | None) -> str | None:
    """Drop characters that break JSON parsing and UTF-8 encoding downstream.

    Tab, newline and carriage return are kept: they are valid in both text and
    JSON, and a model's line breaks carry meaning.
    """
    if text is None:
        return None
    if not text:
        return text
    return _UNSAFE_TEXT_RE.sub("", text)


sanitize_llm_output = sanitize_text


def reask_messages(
    messages: list[dict[str, Any]], reply: Any, correction: str  # noqa: ANN401
) -> list[dict[str, Any]]:
    """The request again, plus the refused reply and what was wrong with it.

    At a fixed low temperature an identical prompt returns the identical bad
    reply, so a re-ask has to change the input; appending (never rewriting)
    keeps the original request a byte-identical prefix for prompt caching.
    """
    if hasattr(reply, "model_dump_json"):
        text = reply.model_dump_json()
    elif isinstance(reply, (dict, list)):
        text = json.dumps(reply, ensure_ascii=False, default=str)
    else:
        text = "" if reply is None else str(reply)
    return [
        *messages,
        {"role": "assistant", "content": text},
        {"role": "user", "content": correction},
    ]


# ---------------------------------------------------------------------------


def parse_llm_json(raw: str) -> Any:  # noqa: ANN401 - the parsed shape is the caller's
    """Parse the JSON an LLM returned, tolerating the usual wrapping.

    Strips a markdown fence and one trailing-comma repair; anything worse is a
    genuine re-ask, not something to guess at. Everything that survives is
    scrubbed with ``sanitize_text`` because decoding is where a lone surrogate
    appears (a model writing ``"\\ud83d"`` only becomes unencodable after
    ``json.loads``).
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[: -len("```")]
        text = text.strip()
    try:
        parsed: Any = json.loads(text)
    except json.JSONDecodeError:
        repaired = re.sub(r",\s*([}\]])", r"\1", text)
        parsed = json.loads(repaired)
    return sanitize_value(parsed)


def sanitize_value(value: object) -> object:
    """Scrub every string inside a decoded JSON value.

    Same purpose as upstream's ``sanitize_value``: a surrogate only becomes
    unencodable after ``json.loads`` turns ``"\\ud83d"`` into one code unit, so
    the parsed object, not the raw text, is what gets cleaned. Typed as
    ``object`` because the input is whatever the model wrote.
    """
    if isinstance(value, str):
        return sanitize_text(value)
    if isinstance(value, dict):
        mapping = cast("dict[object, object]", value)
        return {
            sanitize_text(str(key)) or "": sanitize_value(item)
            for key, item in mapping.items()
        }
    if isinstance(value, list):
        sequence = cast("list[object]", value)
        return [sanitize_value(item) for item in sequence]
    return value


#: Upstream's Union of three provider classes; we have exactly one.
AnyLLMProvider = LLMInterface


@dataclass(frozen=True, slots=True)
class _Truncated:
    """Upstream returns the same shape from ``toktok.truncate``."""

    text: str
    tokens: int


def count_tokens(text: str) -> int:
    """Rough token count: four characters per token.

    Upstream counts with ``toktok`` (a compiled tokenizer). We only need this to
    size batching and neighbour windows, where being off by a few tokens changes
    how much text a call carries, not whether an answer is right. Avoiding the
    dependency keeps the vendored extraction importable without new wheels.
    """
    return max(1, len(text) // 4) if text else 0


def truncate_to_tokens(text: str, max_tokens: int) -> _Truncated:
    """Prefix of ``text`` that fits in ``max_tokens`` by the same estimate."""
    limit = max(max_tokens, 0) * 4
    head = text[:limit]
    return _Truncated(text=head, tokens=count_tokens(head))


class OpenAICompatLLM(LLMInterface):
    """``LLMInterface`` over an OpenAI-compatible ``/chat/completions`` endpoint.

    Retries are ours (transport errors and 429/5xx with backoff) because the
    extraction code hands us its own retry budget and expects the provider to
    spend it, not to swallow it.
    """

    def __init__(
        self,
        *,
        model: str,
        base_url: str,
        api_key: str,
        provider: str = "openai-compatible",
        timeout: float = _CALL_TIMEOUT_S,
        **kwargs: Any,  # noqa: ANN401 - the vendored base class passes provider extras
    ) -> None:
        # Values often arrive from a .env file written on Windows, which leaves
        # a trailing \r on every line; a CR inside a URL makes the request
        # fail with InvalidURL, and a CR in the key fails auth.
        model = model.strip()
        base_url = base_url.strip()
        api_key = api_key.strip()
        super().__init__(
            provider=provider,
            api_key=api_key,
            base_url=base_url,
            model=model,
            timeout=timeout,
            **kwargs,
        )
        self._endpoint = f"{base_url.rstrip('/')}/chat/completions"
        self._api_key = api_key
        self._model = model
        self._timeout = timeout

    # -- capability flags: the extraction code branches on these ------------
    @override
    async def supports_batch_api(self) -> bool:
        # Sequential calls only: a batch API is a provider feature we do not use,
        # and the extractor has a working single-call path.
        return False

    @override
    def supports_vision(self) -> bool | None:
        return False

    @override
    def supports_prompt_caching(self) -> bool:
        return False

    # -- the one call the extractor makes -----------------------------------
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
        # Upstream's wrapper accepts provider-specific keywords (prompt_cache,
        # reasoning_effort, …) and forwards the ones the chosen provider knows.
        # We have one provider and no prompt caching, so extras are ignored
        # rather than rejected: a rejection would break the call site.
        del scope, cached_prefix, attempt_context, strict_schema, kwargs
        payload: dict[str, Any] = {
            "model": self._model,
            "messages": [_sanitize_message(message) for message in messages],
            "temperature": 0.0 if temperature is None else temperature,
        }
        if max_completion_tokens is not None:
            payload["max_tokens"] = max_completion_tokens
        if response_format is not None:
            payload["response_format"] = {"type": "json_object"}

        body = await self._post(payload, max_retries, initial_backoff, max_backoff)
        choices = cast("list[dict[str, Any]]", body.get("choices") or [])
        choice: dict[str, Any] = choices[0] if choices else {}
        message = cast("dict[str, Any]", choice.get("message") or {})
        text = str(message.get("content") or "")
        if choice.get("finish_reason") == "length":
            raise OutputTooLongError(
                f"the model stopped at the token limit after {len(text)} characters"
            )
        usage = _usage_of(body)

        if response_format is None:
            return LLMCallResult(content=text, usage=usage)
        parsed = parse_llm_json(text)
        if skip_validation or not hasattr(response_format, "model_validate"):
            return LLMCallResult(content=parsed, usage=usage)
        model = response_format
        validated: BaseModel = model.model_validate(parsed)
        return LLMCallResult(content=validated, usage=usage)

    @override
    async def verify_connection(self) -> None:
        """One tiny call, so a misconfigured endpoint surfaces at startup."""
        body = await self._post(
            {
                "model": self._model,
                "messages": [{"role": "user", "content": "ping"}],
                "max_tokens": 1,
            },
            max_retries=0,
            initial_backoff=1.0,
            max_backoff=2.0,
        )
        if not body.get("choices"):
            raise RuntimeError("the endpoint answered without a choice")

    @override
    async def cleanup(self) -> None:
        # The client is created per call, so there is nothing to keep open.
        return None

    async def _post(
        self,
        payload: dict[str, Any],
        max_retries: int,
        initial_backoff: float,
        max_backoff: float,
    ) -> dict[str, Any]:
        headers = {"Authorization": f"Bearer {self._api_key}"}
        attempts = max(1, max_retries + 1)
        last_error = ""
        async with httpx.AsyncClient(timeout=self._timeout) as client:
            for attempt in range(attempts):
                try:
                    response = await client.post(
                        self._endpoint, json=payload, headers=headers
                    )
                except httpx.TransportError as exc:
                    last_error = f"{type(exc).__name__}: {exc}"
                else:
                    if response.status_code == 200:
                        return response.json()
                    if response.status_code not in _RETRYABLE_STATUS:
                        # The body can echo the prompt, so only the code travels.
                        raise RuntimeError(
                            f"chat completion failed with HTTP {response.status_code}"
                        )
                    last_error = f"HTTP {response.status_code}"
                if attempt + 1 < attempts:
                    await asyncio.sleep(min(initial_backoff * 2**attempt, max_backoff))
        raise RuntimeError(f"chat completion gave up after {attempts} attempts: {last_error}")


def _sanitize_message(message: dict[str, str]) -> dict[str, str]:
    content = message.get("content")
    return {
        **message,
        "content": sanitize_text(content) or "" if isinstance(content, str) else "",
    }


def _usage_of(body: dict[str, Any]) -> TokenUsage:
    raw = cast("dict[str, object]", body.get("usage") or {})
    prompt = int(cast("int", raw.get("prompt_tokens") or 0))
    completion = int(cast("int", raw.get("completion_tokens") or 0))
    total = int(cast("int", raw.get("total_tokens") or prompt + completion))
    return TokenUsage(
        input_tokens=prompt,
        output_tokens=completion,
        total_tokens=total,
    )
