"""OpenAI-compatible chat client for the eval harness.

The API key is read from the environment and lives only in the request
headers. Nothing in this module prints, logs, or returns it, and callers
must not either: a key that reaches a report file is a leaked key.
"""

from __future__ import annotations

import asyncio
import os
from typing import TYPE_CHECKING, Protocol

import httpx

if TYPE_CHECKING:
    from collections.abc import Sequence

__all__ = [
    "ANSWER_MODEL_ENV",
    "BASE_URL_ENV",
    "ChatClient",
    "ChatError",
    "DEFAULT_ANSWER_MODEL",
    "DEFAULT_JUDGE_MODEL",
    "JUDGE_MODEL_ENV",
    "KEY_ENV",
    "OpenAIChat",
    "Usage",
]

BASE_URL_ENV = "WEFTMEM_EVAL_BASE_URL"
KEY_ENV = "WEFTMEM_EVAL_API_KEY"
ANSWER_MODEL_ENV = "WEFTMEM_ANSWER_MODEL"
JUDGE_MODEL_ENV = "WEFTMEM_JUDGE_MODEL"

DEFAULT_ANSWER_MODEL = "deepseek-v4.1-flash-1017"
DEFAULT_JUDGE_MODEL = "grok-4.7"

#: Enough to ride out a short provider blip, not enough to hide an outage.
_RETRY_ATTEMPTS = 3
_BACKOFF_S = (1.0, 2.0, 4.0)
_RETRYABLE = frozenset({429, 500, 502, 503, 504})


class ChatError(RuntimeError):
    """The provider failed in a way retrying will not fix, or ran out of
    retries. The message names the status, never the request."""


class Usage(Protocol):
    """What one completion consumed. Both numbers are provider-reported."""

    @property
    def prompt_tokens(self) -> int: ...

    @property
    def completion_tokens(self) -> int: ...


class ChatClient(Protocol):
    async def chat(
        self, messages: Sequence[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, Usage]: ...


def _require_env(name: str) -> str:
    value = os.environ.get(name, "").strip()
    if not value:
        raise ChatError(f"{name} is not set")
    return value


class OpenAIChat:
    """`POST {base}/chat/completions`. Retries 429, 5xx and transport failures
    with exponential backoff; any other status fails immediately because
    repeating a 4xx only spends the quota.

    Transport errors are retried because the route to a hosted model is
    routinely flaky (a proxy hop dropping the TLS handshake is not a wrong
    request), and a single blip must not void a whole eval run."""

    def __init__(self, *, base_url: str | None = None, api_key: str | None = None) -> None:
        # An explicit argument is for tests; production always reads the
        # environment so a key never has to be passed through argv.
        self._base_url = (base_url or _require_env(BASE_URL_ENV)).rstrip("/")
        self._api_key = api_key or _require_env(KEY_ENV)

    async def chat(
        self, messages: Sequence[dict[str, str]], model: str, *, temperature: float = 0
    ) -> tuple[str, Usage]:
        payload = {
            "model": model,
            "messages": list(messages),
            "temperature": temperature,
        }
        headers = {"Authorization": f"Bearer {self._api_key}"}
        async with httpx.AsyncClient(timeout=120) as client:
            response: httpx.Response | None = None
            for attempt in range(_RETRY_ATTEMPTS):
                try:
                    response = await client.post(
                        f"{self._base_url}/chat/completions",
                        json=payload,
                        headers=headers,
                    )
                except httpx.TransportError:
                    if attempt + 1 == _RETRY_ATTEMPTS:
                        raise
                    await asyncio.sleep(_BACKOFF_S[attempt])
                    continue
                if response.status_code not in _RETRYABLE:
                    break
                if attempt + 1 == _RETRY_ATTEMPTS:
                    break
                await asyncio.sleep(_BACKOFF_S[attempt])
        if response is None:
            raise ChatError("chat completion never reached the server")
        if response.status_code >= 400:
            # The body can echo the request, so it stays out of the message.
            raise ChatError(f"chat completion failed with HTTP {response.status_code}")
        body = response.json()
        text = body["choices"][0]["message"]["content"]
        usage = body.get("usage") or {}
        return str(text), _ReportedUsage(
            prompt_tokens=int(usage.get("prompt_tokens", 0)),
            completion_tokens=int(usage.get("completion_tokens", 0)),
        )


class _ReportedUsage:
    def __init__(self, *, prompt_tokens: int, completion_tokens: int) -> None:
        self.prompt_tokens = prompt_tokens
        self.completion_tokens = completion_tokens
