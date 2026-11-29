"""Dev probe: which model is refused, and why? Prints status + short body.

Never prints the key; the body is truncated because a gateway may echo headers.
"""

import json
import os
import pathlib
import sys

import httpx

env_file = pathlib.Path("evals/weftmem/.env.local")
try:
    for line in env_file.read_text(encoding="utf-8").splitlines():
        key, _, value = line.partition("=")
        if key and value:
            os.environ.setdefault(key, value)
except OSError as exc:
    sys.exit(f"cannot read {env_file}: {exc}")

base = os.environ["WEFTMEM_EVAL_BASE_URL"].rstrip("/")
headers = {"Authorization": "Bearer " + os.environ["WEFTMEM_EVAL_API_KEY"]}

for model in (os.environ["WEFTMEM_ANSWER_MODEL"], os.environ["WEFTMEM_JUDGE_MODEL"]):
    body = {
        "model": model,
        "messages": [{"role": "user", "content": "Reply with OK"}],
        "temperature": 0,
        "max_tokens": 8,
    }
    try:
        resp = httpx.post(
            f"{base}/chat/completions", headers=headers, json=body, timeout=30
        )
        detail = "" if resp.status_code == 200 else resp.text[:160].replace("\n", " ")
        sys.stdout.write(f"{model}: {resp.status_code} {detail}\n")
    except Exception as exc:  # noqa: BLE001 - a probe prints, it does not recover
        sys.stdout.write(f"{model}: FAIL {type(exc).__name__}: {exc}\n")

_ = json  # kept for parity with the other probe scripts
