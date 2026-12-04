"""SUBSET of Hindsight's ``engine/llm_wrapper.py`` (MIT): the pure helpers only.

Upstream ``llm_wrapper.py`` is a 2,196-line factory over a dozen provider SDKs.
Extraction and consolidation import exactly these helpers from it, and none of
them touches a provider, so they are cut out verbatim (upstream commit
c828c7e, line ranges 245-345 and 355-497) and keep their upstream text:

* ``sanitize_text`` / ``sanitize_llm_output`` / ``sanitize_value``
* ``_escape_control_chars_in_json`` / ``parse_llm_json`` (with ``json_repair``,
  the repair library PipesHub already depends on)
* ``reask_messages``

``OutputTooLongError`` is not defined here: upstream re-exports it from
``llm_interface``, and so does ``weftmem/adapters/hindsight_llm.py``.
"""

import json
import re
from typing import Any

from json_repair import repair_json
from pydantic import BaseModel

__all__ = [
    "parse_llm_json",
    "reask_messages",
    "sanitize_llm_output",
    "sanitize_text",
    "sanitize_value",
]


_UNSAFE_TEXT_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f\ud800-\udfff]")


def sanitize_text(text: str | None) -> str | None:
    """
    Sanitize text by removing characters that break downstream systems.

    Removes:
    - ASCII control characters (0x00-0x08, 0x0B-0x0C, 0x0E-0x1F, 0x7F): break
      json.loads and PostgreSQL UTF-8 encoding; tab (0x09), newline (0x0A), and
      carriage return (0x0D) are preserved as they are valid in text and JSON.
    - Unicode surrogates (U+D800-U+DFFF): Invalid in UTF-8, break LLM APIs

    Surrogate characters are used in UTF-16 encoding but cannot be encoded
    in UTF-8. They can appear in Python strings from improperly decoded data
    (e.g., from JavaScript or broken files): a client may serialize a half-emoji
    split at a boundary as a lone ``\\udXXX`` escape. Such input crashes the
    SentenceTransformers/cross-encoder Rust tokenizers and stdout logging, so
    user content is sanitized at the retain/recall/reflect ingress (see issue
    #1875). Control characters commonly appear in LLM output embedded inside
    JSON string values.
    """
    if text is None:
        return None
    if not text:
        return text
    return _UNSAFE_TEXT_RE.sub("", text)


# Back-compat alias: this helper was originally introduced to scrub LLM *output*;
# it now also scrubs user *input* at ingress, hence the broader name.
sanitize_llm_output = sanitize_text


def sanitize_value(value: Any) -> Any:
    """
    Recursively strip UTF-8-hostile characters from every string in a value.

    ``sanitize_text`` guards a single field. This guards a whole structure — the
    text a provider returned, the dict a structured call parsed, the pydantic
    model it validated into, the ``LLMCallResult`` ``call`` hands back, and
    equally a whole client-supplied retain item — so that *every* such boundary
    is covered at one place instead of each consumer remembering to scrub its
    own fields (see issue #3729). It was introduced to scrub LLM output and now
    also scrubs user input at the retain ingress, hence the broad name.

    It matters beyond embeddings. A lone surrogate is legal in a Python ``str``
    but cannot be UTF-8 encoded, so it also breaks the cross-encoder's Rust
    tokenizer at rerank time, asyncpg on the way into a ``text`` column, and
    stdout logging. ``U+0000`` is rejected by ``jsonb`` as well as ``text``, so a
    retain item carrying one aborts the ``async_operations.task_payload`` INSERT
    no matter which of its fields — content, a tag, a nested ``metadata`` value,
    even a metadata *key* — happens to hold it. Sanitizing where the text enters
    the process means the downstream stages never have to care which field it
    landed in.

    Only strings are touched; ints, floats, datetimes and the like pass through
    as-is. Every container returns the *same object* when nothing inside it
    changed, so the overwhelmingly common clean response is not copied and
    object identity (a validated response model, an enum member) survives
    untouched.
    """
    if isinstance(value, str):
        # A str subclass (a StrEnum member, say) comes back as itself unless it
        # actually carries a hostile character — at which point a plain str is the
        # only safe answer, and the alternative was a crash.
        cleaned = _UNSAFE_TEXT_RE.sub("", value)
        return cleaned if cleaned != value else value

    if isinstance(value, BaseModel):
        updates = {}
        for name, field_value in value.__dict__.items():
            cleaned = sanitize_value(field_value)
            if cleaned is not field_value:
                updates[name] = cleaned
        # ``model_copy`` skips validation, which is what we want: the values are
        # already sanitized, and re-validating could reject a model the provider
        # built with ``model_construct``.
        return value.model_copy(update=updates) if updates else value

    if isinstance(value, dict):
        cleaned_dict = {}
        changed = False
        for key, item in value.items():
            # Keys are sanitized too: a surrogate in a key is just as fatal once
            # the dict is rendered to text or bound to a query parameter.
            cleaned_key = sanitize_value(key)
            cleaned_item = sanitize_value(item)
            changed = changed or cleaned_key is not key or cleaned_item is not item
            cleaned_dict[cleaned_key] = cleaned_item
        return cleaned_dict if changed else value

    # ``call`` returns an ``LLMCallResult`` now, handled by the BaseModel branch
    # above; ``tuple`` stays because a parsed JSON payload can nest either.
    if isinstance(value, (list, tuple)):
        cleaned_items = [sanitize_value(item) for item in value]
        if all(cleaned is original for cleaned, original in zip(cleaned_items, value)):
            return value
        return cleaned_items if isinstance(value, list) else tuple(cleaned_items)

    return value


_JSON_CONTROL_ESCAPES = {"\n": "\\n", "\r": "\\r", "\t": "\\t", "\b": "\\b", "\f": "\\f"}


def _escape_control_chars_in_json(text: str) -> str:
    """Make raw control characters inside JSON string values parseable.

    ``json.loads`` rejects an unescaped control character in a string. Models
    hit this whenever they write a multi-line value (a markdown table, a list,
    a code fence) without escaping the line breaks.

    A line break, tab or form feed inside a string is *content*: it is escaped
    so it survives. Blanking it out instead welds a markdown table onto one
    line, and the damage is invisible downstream (#3361). Every other control
    character carries no meaning in text, so it keeps the historical treatment
    of becoming a space.

    The scan tracks string state because only characters inside a string need
    escaping; the same byte between tokens is junk either way.
    """
    out: list[str] = []
    in_string = False
    escape = False
    for ch in text:
        if in_string and escape:
            escape = False
            out.append(ch)
            continue
        if in_string and ch == "\\":
            escape = True
            out.append(ch)
            continue
        if ch == '"':
            in_string = not in_string
            out.append(ch)
            continue
        if in_string and ch in _JSON_CONTROL_ESCAPES:
            out.append(_JSON_CONTROL_ESCAPES[ch])
            continue
        if ch <= "\x1f" or ch == "\x7f":
            out.append(" ")
            continue
        out.append(ch)
    return "".join(out)


def parse_llm_json(raw: str) -> Any:
    """
    Robustly parse JSON returned by an LLM.

    Handles common LLM output quirks:
    1. Markdown code fences (```json ... ```) — strip them before parsing.
    2. Embedded control characters (\\x00-\\x1f, \\x7f) — escape the ones inside
       string values (so a raw newline stays a line break), drop the ones
       between tokens, and retry if the initial parse fails.
    3. Structural malformation (trailing commas, unterminated strings, single
       quotes, invalid ``\\escape`` sequences) — repaired as a last resort via
       ``json_repair`` (#2547/#2544).

    The repair pass is purely *structural*: it fixes JSON that ``json.loads``
    cannot parse at all. It deliberately does NOT touch content semantics —
    degenerate-but-valid JSON (repetition loops or leaked scaffolding inside
    string values) parses fine here and is out of scope for this helper.

    Every successful parse is passed through ``sanitize_value``. Decoding is
    where an un-encodable surrogate is *born*: a model that writes ``"\\ud83d"``
    emits six harmless ASCII characters, and only ``json.loads`` turns them into a
    lone surrogate no downstream stage can UTF-8 encode (#3729). Scrubbing the raw
    text beforehand cannot see it; scrubbing the parsed object can.

    Args:
        raw: Raw text returned by the LLM.

    Returns:
        Parsed Python object (dict, list, etc.), with model-authored strings
        scrubbed of surrogates and control characters.

    Raises:
        json.JSONDecodeError: If the text cannot be parsed even after cleanup
            and structural repair (e.g. repair yields an empty result).
    """
    text = raw.strip()

    # Strip markdown code fences (some models wrap JSON in ```json ... ```)
    if text.startswith("```"):
        text = text.split("\n", 1)[1] if "\n" in text else text[3:]
        if text.endswith("```"):
            text = text[:-3]
        text = text.strip()

    try:
        return sanitize_value(json.loads(text))
    except json.JSONDecodeError:
        # Some models (e.g. Gemini) embed raw control characters inside JSON
        # string values. Escape them rather than blank them out: a raw newline
        # in a string is the model writing a real line break, and replacing it
        # with a space silently welds a markdown table or list onto one line
        # (#3361). Control characters *outside* a string are noise and are
        # dropped, since nothing meaningful can sit between JSON tokens.
        cleaned = _escape_control_chars_in_json(text)

    try:
        return sanitize_value(json.loads(cleaned))
    except json.JSONDecodeError:
        # Last resort: structural repair of malformed JSON. ``repair_json`` never
        # raises — unrecoverable input yields an empty result ("" / {} / []). Keep
        # failing loudly in that case rather than let an empty object masquerade
        # as a successful parse: callers (retry ladders, the #1833 fail-loud path)
        # rely on JSONDecodeError to retry or surface the failure.
        #
        # Repair the text as the model wrote it, not ``cleaned``. The escaping pass
        # tracks string state by counting quotes, so one unescaped quote inside a
        # value (Gemma 4: ``"... `cmd".",``) flips it, and every newline between
        # later fields is escaped as if it were string content. The repair then sees
        # one long string and returns the first fact plus a list of fragments, which
        # retain drops as malformed (#6729). ``repair_json`` handles raw control
        # characters on its own, and ``sanitize_value`` scrubs what it keeps.
        repaired = repair_json(text, return_objects=True)
        if not repaired:
            raise
        return sanitize_value(repaired)


def reask_messages(messages: list[dict[str, Any]], reply: Any, correction: str) -> list[dict[str, Any]]:
    """The request again, plus the refused reply and what was wrong with it: one re-ask.

    Every structured call that re-asks after a bad reply (retain, consolidation, the
    mental-model delta) goes through here. At a fixed low temperature an identical prompt
    returns the identical bad reply (#3421), so the re-ask must change the input: it quotes
    the reply and the errors. It appends and never rewrites, so the original request stays a
    byte-identical prefix and the provider's prompt cache still covers it.

    The reply goes back as text. A provider parses the body when the call set a
    ``response_format`` (a dict under ``skip_validation``, a model otherwise), and a strict
    request validator refuses anything but a string as ``content`` with a 422 (#4965).
    Serialized, not stringified, so the model reads back the JSON it wrote.
    """
    if isinstance(reply, BaseModel):
        text = reply.model_dump_json()
    elif isinstance(reply, dict | list):
        text = json.dumps(reply, ensure_ascii=False, default=str)
    else:
        text = "" if reply is None else str(reply)
    return [*messages, {"role": "assistant", "content": text}, {"role": "user", "content": correction}]
