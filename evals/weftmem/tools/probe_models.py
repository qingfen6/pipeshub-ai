"""Dev probe: is the eval endpoint reachable and are the model names valid?

Reads the same env vars the harness uses; prints status codes and model ids
only, never the key.
"""

import json
import os
import pathlib
import sys

import httpx

env_file = pathlib.Path("evals/weftmem/.env.local")
if env_file.exists():
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key and value:
            os.environ.setdefault(key, value)

base = os.environ.get("WEFTMEM_EVAL_BASE_URL", "")
key = os.environ.get("WEFTMEM_EVAL_API_KEY", "")
answer = os.environ.get("WEFTMEM_ANSWER_MODEL", "")
judge = os.environ.get("WEFTMEM_JUDGE_MODEL", "")
sys.stdout.write(f"base={base} keyLen={len(key)} answer={answer} judge={judge}\n")

headers = {"Authorization": f"Bearer {key}"}
try:
    with httpx.Client(timeout=30) as client:
        resp = client.get(f"{base.rstrip('/')}/models", headers=headers)
        sys.stdout.write(f"GET /models -> {resp.status_code}\n")
        if resp.status_code == 200:
            ids = [m.get("id", "") for m in resp.json().get("data", [])]
            wanted = [i for i in ids if "grok" in i.lower() or "deepseek" in i.lower()]
            sys.stdout.write(f"model_count={len(ids)} matching={wanted[:12]}\n")
        else:
            sys.stdout.write(resp.text[:300] + "\n")

        body = {
            "model": answer,
            "messages": [{"role": "user", "content": "Reply with the single word OK."}],
            "temperature": 0,
            "max_tokens": 8,
        }
        chat = client.post(
            f"{base.rstrip('/')}/chat/completions", headers=headers, json=body
        )
        sys.stdout.write(f"POST chat({answer}) -> {chat.status_code}\n")
        if chat.status_code == 200:
            data = chat.json()
            text = (data.get("choices") or [{}])[0].get("message", {}).get("content", "")
            sys.stdout.write(f"answer_text={text[:60]!r} usage={json.dumps(data.get('usage'))}\n")
        else:
            sys.stdout.write(chat.text[:300] + "\n")
except Exception as exc:  # noqa: BLE001 - a probe prints, it does not recover
    sys.stdout.write(f"connection failed: {type(exc).__name__}: {exc}\n")


async def _async_probe() -> None:
    """The harness uses AsyncClient; check that path separately."""
    try:
        async with httpx.AsyncClient(timeout=30) as client:
            resp = await client.get(f"{base.rstrip('/')}/models", headers=headers)
            sys.stdout.write(f"ASYNC GET /models -> {resp.status_code}\n")
    except Exception as exc:  # noqa: BLE001 - a probe prints, it does not recover
        sys.stdout.write(f"ASYNC failed: {type(exc).__name__}: {exc}\n")
        sys.stdout.write(f"  cause={exc.__cause__!r}\n")


if __name__ == "__main__":
    import asyncio

    asyncio.run(_async_probe())
