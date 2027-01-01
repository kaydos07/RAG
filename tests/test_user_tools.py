from contextlib import asynccontextmanager
from typing import Any

import pytest
from psycopg.rows import dict_row

import app.tool.user as user_tools
from app.schemas.memory import MemoryCategory


class _FakeCursor:
    def __init__(
        self,
        responses: list[Any],
        calls: list[tuple[str, tuple[Any, ...], Any]],
        row_factory: Any = None,
    ) -> None:
        self._responses = responses
        self._calls = calls
        self._row_factory = row_factory
        self._current: Any = None

    async def __aenter__(self) -> "_FakeCursor":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def execute(self, query: str, params: tuple[Any, ...]) -> None:
        self._calls.append((query, params, self._row_factory))
        if not self._responses:
            self._current = None
            return
        value = self._responses.pop(0)
        if isinstance(value, BaseException):
            raise value
        self._current = value

    async def fetchall(self) -> list[dict[str, Any]]:
        if self._current is None:
            return []
        return list(self._current)

    async def fetchone(self) -> dict[str, Any] | None:
        return self._current


class _FakeConnection:
    def __init__(
        self,
        responses: list[Any],
        calls: list[tuple[str, tuple[Any, ...], Any]],
    ) -> None:
        self._responses = responses
        self._calls = calls

    def cursor(self, *, row_factory: Any = None) -> _FakeCursor:
        return _FakeCursor(self._responses, self._calls, row_factory=row_factory)


def _install_fake_db(
    monkeypatch: pytest.MonkeyPatch,
    responses: list[Any],
) -> tuple[list[tuple[str, tuple[Any, ...], Any]], list[str]]:
    calls: list[tuple[str, tuple[Any, ...], Any]] = []
    lifecycle: list[str] = []

    @asynccontextmanager
    async def fake_get_db_connection() -> Any:
        lifecycle.append("enter")
        try:
            yield _FakeConnection(responses, calls)
        finally:
            lifecycle.append("exit")

    monkeypatch.setattr(user_tools, "get_db_connection", fake_get_db_connection)
    return calls, lifecycle


async def test_save_user_information_inserts_parameterized_pgvector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert user_tools.save_user_information.coroutine is not None

    calls, lifecycle = _install_fake_db(monkeypatch, [None])
    embed_calls: list[tuple[str, str]] = []

    def fake_embedding(content: str, task_type: str) -> list[float]:
        embed_calls.append((content, task_type))
        return [0.1, 0.25, -0.5]

    monkeypatch.setattr(user_tools, "embedding", fake_embedding)

    result = await user_tools.save_user_information.ainvoke(
        {
            "category": MemoryCategory.SKILL_KNOWLEDGE.value,
            "information": "Người dùng dùng FastAPI và PostgreSQL.",
        }
    )

    assert result == {"success": True, "message": "successfully save user's information"}
    assert embed_calls == [("Người dùng dùng FastAPI và PostgreSQL.", "RETRIEVAL_DOCUMENT")]
    assert lifecycle == ["enter", "exit"]
    assert len(calls) == 1
    query, params, row_factory = calls[0]
    assert (
        query
        == "INSERT INTO user_memories (category, content, embedding) VALUES (%s, %s, %s::vector)"
    )
    assert params == (
        "skill_knowledge",
        "Người dùng dùng FastAPI và PostgreSQL.",
        "[0.1,0.25,-0.5]",
    )
    assert row_factory is None


async def test_save_user_information_handles_db_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    _install_fake_db(monkeypatch, [RuntimeError("insert failed")])
    monkeypatch.setattr(user_tools, "embedding", lambda _c, _t: [0.0, 1.0])

    result = await user_tools.save_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "information": "Người dùng tên Alex.",
        }
    )

    assert result["success"] is False
    assert "insert failed" in result["error"]


async def test_get_user_information_empty_category(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, lifecycle = _install_fake_db(monkeypatch, [[]])

    def unexpected_embedding(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("embedding should not be called when category is empty")

    monkeypatch.setattr(user_tools, "embedding", unexpected_embedding)

    result = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "keyword": "địa chỉ",
        }
    )

    assert result == {"success": True, "content": "this category has no valuable content"}
    assert lifecycle == ["enter", "exit"]
    assert len(calls) == 1
    query, params, row_factory = calls[0]
    assert query == "SELECT content FROM user_memories WHERE category = %s AND status = 'Still true'"
    assert params == ("identity",)
    assert row_factory is dict_row


async def test_get_user_information_empty_keyword_skips_embedding_and_rpc(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rows = [{"content": f"fact {i}"} for i in range(8)]
    calls, lifecycle = _install_fake_db(monkeypatch, [rows])

    def unexpected_embedding(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("embedding should not be called when keyword is empty")

    monkeypatch.setattr(user_tools, "embedding", unexpected_embedding)

    result = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.PERSONAL_LIFE_PREFERENCE_NETWORK.value,
            "keyword": "",
            "res_limit": 2,
        }
    )

    assert result == {"success": True, "content": "fact 0\nfact 1\nfact 2\nfact 3\nfact 4"}
    assert lifecycle == ["enter", "exit"]
    assert len(calls) == 1


async def test_get_user_information_hybrid_search_uses_named_rpc_args(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    initial_rows = [
        {"content": "Người dùng thích nhạc jazz buổi tối"},
        {"content": "Người dùng thường uống cà phê đen"},
        {"content": "Người dùng thích nhạc cổ điển khi làm việc"},
    ]
    rpc_rows = [
        {"content": "Người dùng thích nhạc cổ điển khi làm việc"},
        {"content": "Người dùng thích nhạc jazz buổi tối"},
    ]
    calls, lifecycle = _install_fake_db(monkeypatch, [initial_rows, rpc_rows])
    embed_calls: list[tuple[str, str]] = []

    def fake_embedding(content: str, task_type: str) -> list[float]:
        embed_calls.append((content, task_type))
        assert lifecycle == ["enter", "exit"]
        return [0.2, -0.4, 0.8]

    monkeypatch.setattr(user_tools, "embedding", fake_embedding)

    result = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.PERSONAL_LIFE_PREFERENCE_NETWORK.value,
            "keyword": "nhạc yêu thích",
            "res_limit": 2,
        }
    )

    assert result["success"] is True
    lines = result["content"].splitlines()
    assert len(lines) == 2
    assert set(lines) == {
        "Người dùng thích nhạc jazz buổi tối",
        "Người dùng thích nhạc cổ điển khi làm việc",
    }
    assert embed_calls == [("nhạc yêu thích", "RETRIEVAL_QUERY")]
    assert lifecycle == ["enter", "exit", "enter", "exit"]
    assert len(calls) == 2

    select_query, select_params, select_rf = calls[0]
    assert (
        select_query
        == "SELECT content FROM user_memories WHERE category = %s AND status = 'Still true'"
    )
    assert select_params == ("personal_life_preference_network",)
    assert select_rf is dict_row

    rpc_query, rpc_params, rpc_rf = calls[1]
    assert (
        rpc_query
        == "SELECT content FROM get_personal_information("
        "category_query => %s, res_limit => %s, embedding_query => %s::vector)"
    )
    assert rpc_params == ("personal_life_preference_network", 5, "[0.2,-0.4,0.8]")
    assert rpc_rf is dict_row


async def test_get_all_user_information_returns_records_and_empty(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _ = _install_fake_db(
        monkeypatch,
        [
            [{"id": 10, "content": "Học đại học CNTT"}, {"id": 11, "content": "Có chứng chỉ IELTS"}],
            [],
        ],
    )

    first = await user_tools.get_all_user_information.ainvoke(
        {"category": MemoryCategory.EDUCATION_CREDENTIALS.value}
    )
    second = await user_tools.get_all_user_information.ainvoke(
        {"category": MemoryCategory.EDUCATION_CREDENTIALS.value}
    )

    assert first == {
        "success": True,
        "content": [
            {"id": 10, "information": "Học đại học CNTT"},
            {"id": 11, "information": "Có chứng chỉ IELTS"},
        ],
    }
    assert second == {"success": True, "content": []}
    for query, params, row_factory in calls:
        assert (
            query
            == "SELECT id, content FROM user_memories WHERE category = %s AND status = 'Still true'"
        )
        assert params == ("education_credentials",)
        assert row_factory is dict_row


async def test_update_user_information_found_and_not_found(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, _ = _install_fake_db(
        monkeypatch,
        [
            {"id": 42, "content": "Old fact", "status": "Not true anymore"},
            None,
        ],
    )

    updated = await user_tools.update_user_information.ainvoke({"id": 42})
    missing = await user_tools.update_user_information.ainvoke({"id": 999})

    assert updated == {
        "success": True,
        "content": {
            "id": 42,
            "content": "Old fact",
            "status": "Not true anymore",
        },
    }
    assert missing == {"success": False, "error": "User information id 999 not found"}
    for idx, expected_id in enumerate((42, 999)):
        query, params, row_factory = calls[idx]
        assert (
            query
            == "UPDATE user_memories SET status = 'Not true anymore' "
            "WHERE id = %s RETURNING id, content, status"
        )
        assert params == (expected_id,)
        assert row_factory is dict_row
