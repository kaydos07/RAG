import ast
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest
from psycopg.rows import dict_row

import app.tool.user as user_tools
from app.schemas.memory import MemoryCategory
from app.utils.vietnamese_fts import tokenize_vietnamese_for_fts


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


def test_tokenize_vietnamese_for_fts_preserves_compounds_and_filters_punctuation() -> None:
    result = tokenize_vietnamese_for_fts(
        "Tôi là sinh viên công nghệ thông tin! 'quote' \\slash & | : * ____"
    )
    tokens = result.split()

    assert "sinh_viên" in tokens
    assert "công_nghệ" in tokens
    assert "thông_tin" in tokens
    assert "tôi" not in tokens
    assert "là" not in tokens
    for bad in ("'", "\\", "!", "&", "|", ":", "*"):
        assert bad not in result
    assert all(not tok.startswith("_") and not tok.endswith("_") for tok in tokens)


def test_tokenize_vietnamese_for_fts_stopword_fallback_and_empty() -> None:
    all_stopwords = tokenize_vietnamese_for_fts("tôi là của và")
    assert all_stopwords == "tôi là của và"

    assert tokenize_vietnamese_for_fts("") == ""
    assert tokenize_vietnamese_for_fts("   ! & | : ' \\ *   ") == ""


def test_user_tools_module_has_no_bm25s_or_in_memory_rrf() -> None:
    source = Path(user_tools.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.append(node.module)

    assert not any(name == "bm25s" or name.startswith("bm25s.") for name in imported_names)
    assert not hasattr(user_tools, "_reciprocal_rank_fusion")
    assert not hasattr(user_tools, "embedding")


async def test_save_user_information_inserts_tokenized_content_and_pgvector(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    assert user_tools.save_user_information.coroutine is not None

    calls, lifecycle = _install_fake_db(monkeypatch, [None])
    embed_calls: list[tuple[str, str]] = []

    async def fake_aembedding(content: str, task_type: str) -> list[float]:
        embed_calls.append((content, task_type))
        return [0.1, 0.25, -0.5]

    monkeypatch.setattr(user_tools, "aembedding", fake_aembedding)

    fact = "Tôi là sinh viên công nghệ thông tin."
    result = await user_tools.save_user_information.ainvoke(
        {
            "category": MemoryCategory.EDUCATION_CREDENTIALS.value,
            "information": fact,
        }
    )

    assert result == {"success": True, "message": "successfully save user's information"}
    assert embed_calls == [(fact, "RETRIEVAL_DOCUMENT")]
    assert lifecycle == ["enter", "exit"]
    assert len(calls) == 1
    query, params, row_factory = calls[0]
    assert (
        query
        == "INSERT INTO user_memories (category, content, tokenized_content, embedding) "
        "VALUES (%s, %s, %s, %s::vector)"
    )
    assert params == (
        "education_credentials",
        fact,
        tokenize_vietnamese_for_fts(fact),
        "[0.1,0.25,-0.5]",
    )
    assert row_factory is None


async def test_save_user_information_handles_db_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_aembedding(_c: str, _t: str) -> list[float]:
        return [0.0, 1.0]

    _install_fake_db(monkeypatch, [RuntimeError("insert failed")])
    monkeypatch.setattr(user_tools, "aembedding", fake_aembedding)

    result = await user_tools.save_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "information": "Người dùng tên Alex.",
        }
    )

    assert result["success"] is False
    assert "insert failed" in result["error"]


async def test_get_user_information_empty_keyword_uses_limit_query(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    calls, lifecycle = _install_fake_db(
        monkeypatch,
        [
            [{"content": "fact 0"}, {"content": "fact 1"}],
            [],
        ],
    )

    async def unexpected_aembedding(*_args: Any, **_kwargs: Any) -> Any:
        raise AssertionError("aembedding should not be called when keyword is empty")

    monkeypatch.setattr(user_tools, "aembedding", unexpected_aembedding)

    found = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.PERSONAL_LIFE_PREFERENCE_NETWORK.value,
            "keyword": "   ",
            "res_limit": 2,
        }
    )
    empty = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "keyword": "",
            "res_limit": 3,
        }
    )

    assert found == {"success": True, "content": "fact 0\nfact 1"}
    assert empty == {"success": True, "content": "this category has no valuable content"}
    assert lifecycle == ["enter", "exit", "enter", "exit"]
    assert len(calls) == 2

    assert (
        calls[0][0]
        == "SELECT content FROM user_memories "
        "WHERE category = %s AND status = 'Still true' "
        "ORDER BY updated_at DESC, id DESC LIMIT %s"
    )
    assert calls[0][1] == ("personal_life_preference_network", 2)
    assert calls[0][2] is dict_row
    assert calls[1][1] == ("identity", 3)


async def test_get_user_information_single_hybrid_rpc_call(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    rpc_rows = [
        {
            "id": 1,
            "category": "education_credentials",
            "content": "Người dùng là sinh viên công nghệ thông tin",
            "fts_rank": 1,
            "vec_rank": 1,
            "rrf_score": 0.0327868852,
        },
        {
            "id": 2,
            "category": "education_credentials",
            "content": "Quan tâm tới hệ thống phân tán",
            "fts_rank": None,
            "vec_rank": 2,
            "rrf_score": 0.0161290322,
        },
    ]
    calls, lifecycle = _install_fake_db(monkeypatch, [rpc_rows])
    embed_calls: list[tuple[str, str]] = []

    async def fake_aembedding(content: str, task_type: str) -> list[float]:
        embed_calls.append((content, task_type))
        assert lifecycle == []
        return [0.2, -0.4, 0.8]

    monkeypatch.setattr(user_tools, "aembedding", fake_aembedding)

    keyword = "sinh viên công nghệ"
    result = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.EDUCATION_CREDENTIALS.value,
            "keyword": keyword,
            "res_limit": 2,
        }
    )

    assert result == {
        "success": True,
        "content": (
            "Người dùng là sinh viên công nghệ thông tin\n"
            "Quan tâm tới hệ thống phân tán"
        ),
    }
    assert embed_calls == [(keyword, "RETRIEVAL_QUERY")]
    assert lifecycle == ["enter", "exit"]
    assert len(calls) == 1

    rpc_query, rpc_params, rpc_rf = calls[0]
    assert (
        rpc_query
        == "SELECT id, category, content, fts_rank, vec_rank, rrf_score "
        "FROM public.hybrid_search_user_memories("
        "query_text => %s, "
        "query_embedding => %s::vector, "
        "category_filter => %s, "
        "match_count => %s, "
        "rrf_k => %s)"
    )
    assert rpc_params == (
        tokenize_vietnamese_for_fts(keyword),
        "[0.2,-0.4,0.8]",
        "education_credentials",
        2,
        60,
    )
    assert rpc_rf is dict_row


async def test_get_user_information_empty_rpc_result_and_db_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    async def fake_aembedding(_c: str, _t: str) -> list[float]:
        return [0.5, 0.5]

    _install_fake_db(monkeypatch, [[], RuntimeError("rpc failed")])
    monkeypatch.setattr(user_tools, "aembedding", fake_aembedding)

    empty_res = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "keyword": "địa chỉ",
        }
    )
    err_res = await user_tools.get_user_information.ainvoke(
        {
            "category": MemoryCategory.IDENTITY.value,
            "keyword": "địa chỉ",
        }
    )

    assert empty_res == {"success": True, "content": "this category has no valuable content"}
    assert err_res["success"] is False
    assert "rpc failed" in err_res["error"]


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
