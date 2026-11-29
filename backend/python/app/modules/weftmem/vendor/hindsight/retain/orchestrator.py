"""Subset of Hindsight's retain orchestrator (MIT) — one pure helper only.

The full ``retain/orchestrator.py`` is the stage that writes facts to PostgreSQL
(``get_memories``, ``fq_table``, ``db_utils``), which WeftMem replaces with its
own stores. ``fact_extraction`` imports exactly one symbol from it —
``parse_datetime_flexible`` — and nothing else, so this module carries just that
function, copied verbatim from upstream commit c828c7e.

Keeping the module name and the symbol means ``fact_extraction.py`` needs no
further edit, and the boundary between "algorithm" and "storage" stays visible:
if extraction ever needs something else from the orchestrator, this file stops
being a subset and the decision has to be taken deliberately.
"""

from __future__ import annotations

from datetime import UTC, datetime, tzinfo
from typing import Any

from ..stored_dates import is_placeholder_date

__all__ = ["parse_datetime_flexible"]


def parse_datetime_flexible(value: Any, default_tz: tzinfo = UTC) -> datetime:  # noqa: ANN401 - upstream signature
    """Parse a datetime value that could be either a datetime object or an ISO string.

    This handles datetime values from both direct Python calls and deserialized JSON
    (where datetime objects are serialized as ISO strings).

    Args:
        value: Either a datetime object or an ISO format string
        default_tz: Zone a value with no UTC offset is read in

    Returns:
        datetime object (timezone-aware)

    Raises:
        TypeError: If value is neither datetime nor string
        ValueError: If string is not a valid ISO datetime, or the value is a year-1/9999
            placeholder (stored, it becomes Postgres infinity — see ``stored_dates``)
    """
    if isinstance(value, str):
        # Parse ISO format string (handles both 'Z' and '+00:00' timezone formats)
        value = datetime.fromisoformat(value.replace("Z", "+00:00"))
    if isinstance(value, datetime):
        if is_placeholder_date(value):
            raise ValueError(f"Date year {value.year} is a placeholder, not a date.")
        # Ensure timezone-aware
        if value.tzinfo is None:
            return value.replace(tzinfo=default_tz)
        return value
    raise TypeError(f"Expected datetime or string, got {type(value).__name__}")
