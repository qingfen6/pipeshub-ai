"""The JSON helpers are Hindsight's own, reached through the bridge.

`parse_llm_json` used to be a stdlib rewrite; it is now the upstream function
(``json_repair`` is already a PipesHub dependency), so these pin the behaviour
the extraction retry ladder relies on.
"""

from __future__ import annotations

import json

import pytest

from app.modules.weftmem.adapters import hindsight_llm
from app.modules.weftmem.vendor.hindsight import llm_wrapper


def test_the_bridge_re_exports_the_vendored_helpers() -> None:
    for name in (
        "parse_llm_json",
        "reask_messages",
        "sanitize_text",
        "sanitize_llm_output",
        "sanitize_value",
    ):
        assert getattr(hindsight_llm, name) is getattr(llm_wrapper, name)


def test_a_markdown_fence_is_stripped() -> None:
    assert llm_wrapper.parse_llm_json('```json\n{"facts": []}\n```') == {"facts": []}


def test_a_raw_line_break_inside_a_string_is_kept_as_one() -> None:
    parsed = llm_wrapper.parse_llm_json('{"what": "line one\nline two"}')
    assert parsed == {"what": "line one\nline two"}


def test_a_trailing_comma_is_repaired() -> None:
    assert llm_wrapper.parse_llm_json('{"facts": [1, 2,],}') == {"facts": [1, 2]}


def test_unrecoverable_text_raises_so_the_retry_ladder_can_act() -> None:
    with pytest.raises(json.JSONDecodeError):
        _ = llm_wrapper.parse_llm_json("I could not find any facts, sorry.")


def test_a_lone_surrogate_does_not_survive_decoding() -> None:
    """``"\\ud83d"`` is harmless ASCII until json.loads makes it one code unit."""
    parsed = llm_wrapper.parse_llm_json('{"what": "caf\\ud83d"}')
    assert parsed == {"what": "caf"}
    _ = json.dumps(parsed, ensure_ascii=False).encode("utf-8")


def test_a_re_ask_appends_and_keeps_the_original_prefix() -> None:
    original = [{"role": "user", "content": "extract"}]
    asked = llm_wrapper.reask_messages(original, {"facts": "nope"}, "use a list")
    assert asked[:1] == original
    assert asked[1] == {"role": "assistant", "content": '{"facts": "nope"}'}
    assert asked[2] == {"role": "user", "content": "use a list"}
    assert len(original) == 1
