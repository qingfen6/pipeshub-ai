"""Smoke tests for the vendored Hindsight modules.

They are not our code, so these do not test behaviour exhaustively: they pin the
few entry points WeftMem calls, which is what breaks first when the vendored
files are re-copied from a newer upstream commit.
"""

from __future__ import annotations

from datetime import UTC, datetime

from app.modules.weftmem.vendor.hindsight.chinese_temporal_periods import (
    extract_chinese_period,
)
from app.modules.weftmem.vendor.hindsight.search import recall_boost
from app.modules.weftmem.vendor.hindsight.temporal_periods import NO_TEMPORAL_CONSTRAINT

NOW = datetime(2026, 11, 28, 9, 0, tzinfo=UTC)


def test_chinese_period_parses_a_year_range() -> None:
    found = extract_chinese_period("去年他搬到杭州", NOW)

    assert found is not NO_TEMPORAL_CONSTRAINT
    assert found is not None
    start, end = found
    assert (start.year, end.year) == (2025, 2025)


def test_chinese_period_parses_a_month_range() -> None:
    found = extract_chinese_period("上个月我们在宁波见面", NOW)

    assert found is not NO_TEMPORAL_CONSTRAINT
    assert found is not None
    start, end = found
    assert (start.year, start.month) == (2026, 10)
    assert (end.year, end.month) == (2026, 10)


def test_a_question_without_a_time_word_yields_none() -> None:
    # None means "no period", which the caller treats as "search all time".
    assert extract_chinese_period("他喜欢喝咖啡", NOW) is None


def test_boost_levels_are_ordered() -> None:
    levels = recall_boost.BOOST_LEVELS

    assert set(levels) == {"low", "medium", "high"}
    assert levels["low"].additive < levels["medium"].additive < levels["high"].additive


def test_additive_boost_ranks_a_boosted_source_above_an_unboosted_one() -> None:
    # `source_ranks` is keyed by "<arm>_rank"; a boosted arm adds to the score,
    # so the same candidate scores higher with the boost than without it.
    boosted = recall_boost.additive_strategy_boost(
        {"lexical_rank": 1, "dense_rank": 1}, {"lexical": "high"}
    )
    plain = recall_boost.additive_strategy_boost({"lexical_rank": 1, "dense_rank": 1}, {})

    assert boosted > plain == 0.0
