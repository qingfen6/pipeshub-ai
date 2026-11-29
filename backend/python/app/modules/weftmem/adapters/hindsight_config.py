"""The handful of settings Hindsight's fact extraction reads, with its defaults.

Upstream builds these from ~25 environment variables spread over a 6,700-line
config module, which we do not vendor. Only the fields the extraction code
actually touches are declared here, and every default is copied from upstream's
``DEFAULT_RETAIN_*`` / ``DEFAULT_LLM_*`` constants at commit c828c7e, so the
extractor behaves as its authors tuned it rather than as we guessed.

Anything else WeftMem wants to change (a mission, a language) becomes a field
here — deliberately, with its reason — instead of a new environment variable.
"""

from __future__ import annotations

from dataclasses import dataclass

__all__ = ["HindsightRetainConfig"]


@dataclass(frozen=True, slots=True)
class HindsightRetainConfig:
    """Exactly the attributes ``retain/fact_extraction.py`` reads off ``config``."""

    # How much text one extraction call carries. Characters, not tokens: the
    # upstream default is 3000, which keeps one call's JSON answer well inside
    # the completion cap.
    retain_chunk_size: int = 3_000
    retain_structured_chunk_size: int | None = None
    # Neighbouring text handed to a chunk as context, beyond its own window.
    retain_chunk_context_tokens: int = 0
    retain_max_completion_tokens: int = 64_000
    retain_max_attachments_per_chunk: int = 8

    # "concise" asks for terse facts; "verbose"/"custom" lengthen the prompt.
    retain_extraction_mode: str = "concise"
    # A declarative spec of what is worth retaining. None = extract everything
    # the default prompt considers memorable; WeftMem can narrow it per agent.
    retain_mission: str | None = None
    retain_custom_instructions: str | None = None
    retain_optional_fact_dimensions: bool = False
    retain_extract_causal_links: bool = True

    # The batch API is a provider feature we do not use (supports_batch_api is
    # False on our adapter), so this stays off and extraction runs per chunk.
    retain_batch_enabled: bool = False
    retain_batch_poll_interval_seconds: int = 60

    # Model call behaviour. Temperature 0.1 is upstream's retain setting: low
    # enough for stable JSON, not so low that the model repeats one phrasing.
    llm_temperature_retain: float | None = 0.1
    llm_max_retries: int = 3
    llm_initial_backoff: float = 1.0
    llm_max_backoff: float = 60.0
    retain_llm_max_retries: int | None = None
    retain_llm_initial_backoff: float | None = None
    retain_llm_max_backoff: float | None = None
    # Strict grammar-enforced schemas: an OpenAI-compatible gateway may not
    # support them, so they stay off and the extractor falls back to re-asking.
    llm_strict_schema_retain: bool = False
    llm_supports_string_pattern: bool = False
    llm_output_language: str | None = None

    # Entity handling: free-form labels let a Chinese conversation produce
    # entities instead of being squeezed into an English label set.
    entity_labels: list[str] | None = None
    entities_allow_free_form: bool = True
    default_observation_scopes: str | list[str] | None = None
