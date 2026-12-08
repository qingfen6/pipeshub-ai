"""The config adapter must say what upstream says, and cover what extraction reads.

Upstream builds its config from ~25 environment variables over a 6,700-line
module that is not vendored. Ours is a plain dataclass whose defaults are copied
from upstream's ``DEFAULT_*`` constants (commit c828c7e, ``hindsight_api/config.py``),
so these tests are what makes drift loud: a default that no longer matches, or a
setting the vendored code starts reading that the dataclass lacks, fails here
instead of being silently defaulted.
"""

from __future__ import annotations

import ast
import asyncio
from dataclasses import fields
from pathlib import Path

import pytest

import app.modules.weftmem.vendor.hindsight as hindsight_vendor
from app.modules.weftmem.adapters.hindsight_config import (
    HindsightConsolidationConfig,
    HindsightRetainConfig,
)
from app.modules.weftmem.adapters.hindsight_llm import OpenAICompatLLM

VENDOR = Path(hindsight_vendor.__file__).parent
EXTRACTION = VENDOR / "retain" / "fact_extraction.py"

#: field -> (upstream value, where upstream sets it in config.py at c828c7e)
UPSTREAM_DEFAULTS: dict[str, tuple[object, str]] = {
    "retain_chunk_size": (3000, "DEFAULT_RETAIN_CHUNK_SIZE :2051"),
    "retain_structured_chunk_size": (None, "optional, unset by default :5953"),
    "retain_chunk_context_tokens": (0, "DEFAULT_RETAIN_CHUNK_CONTEXT_TOKENS :2053"),
    "retain_max_completion_tokens": (
        64000,
        "DEFAULT_RETAIN_MAX_COMPLETION_TOKENS :2050",
    ),
    "retain_max_attachments_per_chunk": (
        8,
        "DEFAULT_RETAIN_MAX_ATTACHMENTS_PER_CHUNK :2096",
    ),
    "retain_extraction_mode": ("concise", "DEFAULT_RETAIN_EXTRACTION_MODE :2068"),
    "retain_mission": (None, "DEFAULT_RETAIN_MISSION :2070"),
    "retain_custom_instructions": (None, "DEFAULT_RETAIN_CUSTOM_INSTRUCTIONS :2071"),
    "retain_optional_fact_dimensions": (
        False,
        "DEFAULT_RETAIN_OPTIONAL_FACT_DIMENSIONS :2067",
    ),
    "retain_extract_causal_links": (True, "DEFAULT_RETAIN_EXTRACT_CAUSAL_LINKS :2054"),
    "retain_batch_enabled": (False, "DEFAULT_RETAIN_BATCH_ENABLED :2111"),
    "retain_batch_poll_interval_seconds": (
        60,
        "DEFAULT_RETAIN_BATCH_POLL_INTERVAL_SECONDS :2114",
    ),
    "llm_temperature_retain": (0.1, "DEFAULT_LLM_TEMPERATURE_RETAIN :293"),
    "llm_max_retries": (3, "DEFAULT_LLM_MAX_RETRIES :1414"),
    "llm_initial_backoff": (1.0, "DEFAULT_LLM_INITIAL_BACKOFF :1415"),
    "llm_max_backoff": (60.0, "DEFAULT_LLM_MAX_BACKOFF :1416"),
    "retain_llm_max_retries": (None, "unset falls back to llm_max_retries :5296"),
    "retain_llm_initial_backoff": (None, "unset falls back :5297"),
    "retain_llm_max_backoff": (None, "unset falls back"),
    "llm_strict_schema_retain": (False, "DEFAULT_LLM_STRICT_SCHEMA :1387"),
    "llm_supports_string_pattern": (False, "DEFAULT_LLM_SUPPORTS_STRING_PATTERN :1399"),
    "llm_output_language": (None, "unset by default :5177"),
    "entity_labels": (None, "bank default :6225"),
    "entities_allow_free_form": (True, "bank default :6226"),
    "default_observation_scopes": (None, "DEFAULT_DEFAULT_OBSERVATION_SCOPES :2275"),
}


def _config_attributes_read_by(path: Path) -> set[str]:
    tree = ast.parse(path.read_text(encoding="utf-8"))
    return {
        node.attr
        for node in ast.walk(tree)
        if isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "config"
    }


def test_the_dataclass_has_every_setting_extraction_reads() -> None:
    declared = {field.name for field in fields(HindsightRetainConfig)}
    assert _config_attributes_read_by(EXTRACTION) - declared == set()


def test_the_dataclass_declares_nothing_extraction_does_not_read() -> None:
    """A setting nobody reads is a knob that does nothing."""
    declared = {field.name for field in fields(HindsightRetainConfig)}
    assert declared - _config_attributes_read_by(EXTRACTION) == set()


def test_every_declared_setting_has_a_recorded_upstream_default() -> None:
    declared = {field.name for field in fields(HindsightRetainConfig)}
    assert declared == set(UPSTREAM_DEFAULTS)


@pytest.mark.parametrize(("name", "expected"), sorted(UPSTREAM_DEFAULTS.items()))
def test_default_equals_upstream(name: str, expected: tuple[object, str]) -> None:
    assert getattr(HindsightRetainConfig(), name) == expected[0], expected[1]


# --- the database-backed batch API must stay unreachable ---------------------

#: Upstream functions that read the batch-API state from PostgreSQL. They import
#: ``..db_utils`` / ``..task_backend``, which are not vendored.
BATCH_API_FUNCTIONS = frozenset(
    {"_write_batch_extraction_errors", "extract_facts_from_contents_batch_api"}
)
NOT_VENDORED = frozenset({"db_utils", "task_backend"})


def test_unvendored_imports_sit_only_in_batch_api_functions() -> None:
    tree = ast.parse(EXTRACTION.read_text(encoding="utf-8"))
    offenders: list[str] = []
    for top in tree.body:
        if isinstance(top, ast.ImportFrom) and top.module in NOT_VENDORED:
            offenders.append(f"module level: {top.module}")
        if not isinstance(top, ast.FunctionDef | ast.AsyncFunctionDef):
            continue
        offenders.extend(
            f"{top.name}: {node.module}"
            for node in ast.walk(top)
            if isinstance(node, ast.ImportFrom)
            and node.module in NOT_VENDORED
            and top.name not in BATCH_API_FUNCTIONS
        )
    assert offenders == []


def test_consolidation_semantic_dedup_defaults_match_upstream() -> None:
    config = HindsightConsolidationConfig()
    assert config.consolidation_dedup_threshold == 0.97
    assert config.consolidation_dedup_top_k == 5


def test_the_batch_api_is_switched_off_at_both_ends() -> None:
    llm = OpenAICompatLLM(model="m", base_url="http://x", api_key="k")
    assert HindsightRetainConfig().retain_batch_enabled is False
    assert asyncio.run(llm.supports_batch_api()) is False
