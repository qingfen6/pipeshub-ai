from __future__ import annotations

import json
import sqlite3
from typing import TYPE_CHECKING

import pytest

from app.agent_loop_lib.modules.providers.memory.base import MemoryScope
from app.agent_loop_lib.modules.providers.memory.sqlite import (
    SQLiteMemoryProvider,
    _fts_query,
)

if TYPE_CHECKING:
    from collections.abc import AsyncIterator
    from pathlib import Path


@pytest.fixture
async def provider() -> AsyncIterator[SQLiteMemoryProvider]:
    p = SQLiteMemoryProvider()
    yield p
    await p.close()


async def _contents(p: SQLiteMemoryProvider, query: str, **kw) -> list[str]:
    return [r.content for r in await p.search(query, **kw)]


class TestChinese:
    async def test_two_char_query(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("用户住在杭州")
        await provider.add("今天天气很好")
        assert await _contents(provider, "杭州") == ["用户住在杭州"]

    async def test_longer_query_sharing_a_substring(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        await provider.add("用户住在杭州")
        await provider.add("今天天气很好")
        assert await _contents(provider, "住在杭州哪里") == ["用户住在杭州"]

    async def test_single_char_query(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("用户住在杭州")
        await provider.add("今天天气很好")
        assert await _contents(provider, "杭") == ["用户住在杭州"]

    async def test_unrelated_query_returns_nothing(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        await provider.add("用户住在杭州")
        assert await _contents(provider, "北京") == []

    async def test_more_overlap_ranks_higher(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        await provider.add("他喜欢杭州的西湖")
        await provider.add("用户住在杭州")
        results = await _contents(provider, "用户住在杭州")
        assert results[0] == "用户住在杭州"

    async def test_mixed_with_english(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("用户使用iPhone手机")
        await provider.add("用户使用安卓手机")
        assert await _contents(provider, "iPhone") == ["用户使用iPhone手机"]
        assert (await _contents(provider, "手机 iPhone"))[0] == "用户使用iPhone手机"
        assert sorted(await _contents(provider, "手机")) == [
            "用户使用iPhone手机",
            "用户使用安卓手机",
        ]

    async def test_query_attached_to_latin_word(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        await provider.add("项目使用Python开发")
        assert await _contents(provider, "Python开发") == ["项目使用Python开发"]


class TestJapaneseAndKorean:
    async def test_japanese(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("ユーザーは東京に住んでいます")
        await provider.add("明日は雨が降るでしょう")
        assert await _contents(provider, "東京") == ["ユーザーは東京に住んでいます"]
        assert await _contents(provider, "東京に住んでいる") == [
            "ユーザーは東京に住んでいます"
        ]
        assert await _contents(provider, "ユーザー") == ["ユーザーは東京に住んでいます"]

    async def test_korean(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("사용자는 서울에 살고 있습니다")
        await provider.add("내일은 비가 옵니다")
        assert await _contents(provider, "서울") == ["사용자는 서울에 살고 있습니다"]


class TestEnglishRegression:
    async def test_word_match(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("The user lives in Hangzhou")
        await provider.add("It will rain tomorrow")
        assert await _contents(provider, "hangzhou") == ["The user lives in Hangzhou"]

    async def test_substring_of_a_word_does_not_match(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        await provider.add("category theory")
        assert await _contents(provider, "cat") == []

    async def test_any_word_matches(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("alpha beta")
        await provider.add("gamma")
        assert sorted(await _contents(provider, "alpha gamma")) == [
            "alpha beta",
            "gamma",
        ]

    async def test_fts_operators_are_inert(self) -> None:
        assert _fts_query('foo-bar "baz" AND') == '"foo" OR "bar" OR "baz" OR "AND"'

    async def test_punctuation_only_query(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("hello")
        assert await provider.search("!!! ???") == []

    async def test_stored_content_is_returned_verbatim(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        memory_id = await provider.add("用户住在杭州 lives in Hangzhou", {"k": "v"})
        got = await provider.get(memory_id)
        assert got is not None
        assert got.content == "用户住在杭州 lives in Hangzhou"
        hits = await provider.search("杭州")
        assert hits[0].content == "用户住在杭州 lives in Hangzhou"
        assert hits[0].metadata == {"k": "v"}


class TestScopeAndLifecycle:
    async def test_scope_isolation(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("用户住在杭州", scope=MemoryScope(user_id="u1"))
        await provider.add("用户住在北京", scope=MemoryScope(user_id="u2"))
        assert await _contents(provider, "用户", scope=MemoryScope(user_id="u1")) == [
            "用户住在杭州"
        ]
        assert await _contents(provider, "杭州", scope=MemoryScope(user_id="u2")) == []

    async def test_delete_removes_from_index(
        self, provider: SQLiteMemoryProvider
    ) -> None:
        memory_id = await provider.add("用户住在杭州")
        await provider.delete(memory_id)
        assert await _contents(provider, "杭州") == []

    async def test_clear_by_scope(self, provider: SQLiteMemoryProvider) -> None:
        await provider.add("用户住在杭州", scope=MemoryScope(user_id="u1"))
        await provider.add("用户住在杭州", scope=MemoryScope(user_id="u2"))
        await provider.clear(MemoryScope(user_id="u1"))
        assert len(await provider.search("杭州")) == 1


def _create_legacy_db(path: Path, rows: dict[str, str]) -> None:
    """Build a database exactly as the previous version wrote it: raw content
    in the FTS table and `user_version` left at 0."""
    conn = sqlite3.connect(path)
    conn.execute(
        "CREATE TABLE memories (id TEXT PRIMARY KEY, content TEXT NOT NULL,"
        " metadata TEXT NOT NULL, agent_id TEXT, user_id TEXT, session_id TEXT,"
        " team_id TEXT, created_at TEXT NOT NULL)"
    )
    conn.execute(
        "CREATE VIRTUAL TABLE memories_fts USING fts5(memory_id UNINDEXED, content)"
    )
    for memory_id, content in rows.items():
        conn.execute(
            "INSERT INTO memories VALUES (?, ?, ?, NULL, 'u1', NULL, NULL, ?)",
            (memory_id, content, json.dumps({"src": memory_id}), "2024-01-01"),
        )
        conn.execute(
            "INSERT INTO memories_fts (memory_id, content) VALUES (?, ?)",
            (memory_id, content),
        )
    conn.commit()
    conn.close()


class TestLegacyDatabaseUpgrade:
    async def test_existing_rows_become_searchable_without_data_loss(
        self, tmp_path: Path
    ) -> None:
        db = tmp_path / "memory.db"
        _create_legacy_db(
            db,
            {"a": "用户住在杭州", "b": "The user likes tea", "c": "明日は雨です"},
        )

        # Before the upgrade the run is a single token, so a partial query misses.
        raw = sqlite3.connect(db)
        assert (
            raw.execute(
                "SELECT count(*) FROM memories_fts WHERE memories_fts MATCH '杭州'"
            ).fetchone()[0]
            == 0
        )
        raw.close()

        p = SQLiteMemoryProvider(str(db))
        try:
            assert await _contents(p, "杭州") == ["用户住在杭州"]
            assert await _contents(p, "tea") == ["The user likes tea"]
            assert await _contents(p, "雨") == ["明日は雨です"]
            got = await p.get("a")
            assert got is not None
            assert got.content == "用户住在杭州"
            assert got.metadata == {"src": "a"}
        finally:
            await p.close()

        check = sqlite3.connect(db)
        assert check.execute("SELECT count(*) FROM memories").fetchone()[0] == 3
        assert check.execute("SELECT count(*) FROM memories_fts").fetchone()[0] == 3
        check.close()

    async def test_upgrade_runs_once(self, tmp_path: Path) -> None:
        db = tmp_path / "memory.db"
        _create_legacy_db(db, {"a": "用户住在杭州"})

        first = SQLiteMemoryProvider(str(db))
        await first.search("杭州")
        await first.close()

        second = SQLiteMemoryProvider(str(db))
        try:
            assert await _contents(second, "杭州") == ["用户住在杭州"]
            check = sqlite3.connect(db)
            assert check.execute("SELECT count(*) FROM memories_fts").fetchone()[0] == 1
            check.close()
        finally:
            await second.close()

    async def test_new_database_persists_across_reopen(self, tmp_path: Path) -> None:
        db = tmp_path / "memory.db"
        first = SQLiteMemoryProvider(str(db))
        await first.add("用户住在杭州")
        await first.close()

        second = SQLiteMemoryProvider(str(db))
        try:
            assert await _contents(second, "杭州") == ["用户住在杭州"]
        finally:
            await second.close()
