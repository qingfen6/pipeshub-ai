"""Entity names: Hindsight's intake rules and its in-batch merge.

The helpers are upstream's, vendored; these tests pin that they are wired in the
way upstream's `_intrabatch_canonical_map` wires them, including the case it
exists to get right: two people who share a surname stay two people.
"""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

from app.modules.weftmem.adapters import entity_resolution
from app.modules.weftmem.adapters.entity_resolution import (
    resolve_entities,
    resolve_entities_across_batches,
)
from app.modules.weftmem.models import entity_key

if TYPE_CHECKING:
    import pytest


def test_intake_collapses_whitespace_and_drops_blanks_and_duplicates() -> None:
    [names] = resolve_entities([["Nate", "  nate ", "Joanna\nSmith", "", "   "]])
    assert names == ("Nate", "Joanna Smith")


def test_an_oversized_name_is_an_extraction_artifact_and_is_dropped() -> None:
    [names] = resolve_entities([["Nate", "x" * 600]])
    assert names == ("Nate",)


def test_a_plural_and_a_typo_merge_into_one_spelling_across_facts() -> None:
    resolved = resolve_entities(
        [
            ["Nate", "turtle"],
            ["Nate", "turtles"],
            ["Nate", "turtles"],
            ["Joanna", "Jo anna"],
        ]
    )
    # The most-mentioned spelling of each cluster wins.
    assert resolved[0] == ("Nate", "turtles")
    assert resolved[1] == ("Nate", "turtles")
    assert resolved[3] == ("Joanna",)


def test_two_people_who_share_a_surname_stay_two_people() -> None:
    [names] = resolve_entities([["Dr John Richardson", "Dr Jane Richardson"]])
    assert names == ("Dr John Richardson", "Dr Jane Richardson")


def test_two_numbered_things_stay_two_things() -> None:
    [names] = resolve_entities([["Room 101", "Room 102"]])
    assert names == ("Room 101", "Room 102")


def test_a_fact_keeps_the_order_of_its_entities() -> None:
    [names] = resolve_entities([["Zed", "Amy", "Bob"]])
    assert names == ("Zed", "Amy", "Bob")


def test_alignment_with_the_input_is_by_index() -> None:
    resolved = resolve_entities([["A"], [], ["B"]])
    assert resolved == [("A",), (), ("B",)]


def test_one_name_has_nothing_to_merge_with() -> None:
    assert resolve_entities([["Nate"]]) == [("Nate",)]
    assert resolve_entities([]) == []


def test_past_the_cap_the_pass_is_skipped_loudly(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture
) -> None:
    monkeypatch.setattr(entity_resolution, "INTRABATCH_MAX_NAMES", 3)
    caplog.set_level(logging.WARNING, logger=entity_resolution.logger.name)

    resolved = resolve_entities([["turtle", "turtles", "Nate", "Joanna"]])

    assert resolved == [("turtle", "turtles", "Nate", "Joanna")]
    assert "Skipping in-batch entity dedup" in caplog.text


def test_entity_key_is_case_and_whitespace() -> None:
    assert entity_key("Mock  Turtle") == entity_key("mock turtle")
    assert entity_key(" Nate ") == "nate"
    assert entity_key("Straße") == entity_key("STRASSE")


async def test_registry_reuses_entity_across_batches_and_preserves_scope() -> None:
    from app.modules.weftmem.memory_store import InMemoryMemoryStore
    from app.modules.weftmem.models import Scope

    store = InMemoryMemoryStore()
    first = await resolve_entities_across_batches(
        store, Scope(org_id="org", user_id="u"), [["Nate Smith", "turtles"]]
    )
    second = await resolve_entities_across_batches(
        store, Scope(org_id="org", user_id="u"), [["nate smith", "Turtles"]]
    )
    other = await resolve_entities_across_batches(
        store, Scope(org_id="org", user_id="other"), [["NATE SMITH"]]
    )

    assert first == [("Nate Smith", "turtles")]
    assert second == [("Nate Smith", "turtles")]
    assert other == [("NATE SMITH",)]
