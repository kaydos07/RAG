import logging
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from typing import Any

import psycopg
import pytest
from psycopg.rows import dict_row

import app.config.checkpointer as checkpointer_mod
import app.config.database as database_mod
import app.services.user_profile as profile_service


class _FakeCursor:
    def __init__(self, row_provider: Any, calls: list[tuple[str, tuple[Any, ...], Any]]) -> None:
        self._row_provider = row_provider
        self._calls = calls
        self._row_factory: Any = None
        self._result: Any = None

    def configure(self, row_factory: Any) -> "_FakeCursor":
        self._row_factory = row_factory
        return self

    async def __aenter__(self) -> "_FakeCursor":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None

    async def execute(self, query: str, params: tuple[Any, ...]) -> None:
        self._calls.append((query, params, self._row_factory))
        value = self._row_provider() if callable(self._row_provider) else self._row_provider
        if isinstance(value, BaseException):
            raise value
        self._result = value

    async def fetchone(self) -> Any:
        return self._result


class _FakeConnection:
    def __init__(self, row_provider: Any, calls: list[tuple[str, tuple[Any, ...], Any]]) -> None:
        self._row_provider = row_provider
        self._calls = calls

    def cursor(self, *, row_factory: Any = None) -> _FakeCursor:
        return _FakeCursor(self._row_provider, self._calls).configure(row_factory)

    async def __aenter__(self) -> "_FakeConnection":
        return self

    async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
        return None


class _FakePool:
    def __init__(
        self,
        row_provider: Any = None,
        *,
        connect_error: BaseException | None = None,
    ) -> None:
        self._row_provider = row_provider
        self._connect_error = connect_error
        self.calls: list[tuple[str, tuple[Any, ...], Any]] = []

    @asynccontextmanager
    async def connection(self) -> Any:
        if self._connect_error is not None:
            raise self._connect_error
        yield _FakeConnection(self._row_provider, self.calls)


async def test_get_user_profile_returns_full_row() -> None:
    now = datetime(2026, 12, 31, 9, 0, 0, tzinfo=UTC)
    expected = {
        "user_id": "u-123",
        "full_name": "Alex Doe",
        "birth_year": 2000,
        "occupation_or_school": "Software Engineer",
        "timezone": "Asia/Tokyo",
        "communication_style": "concise",
        "extra_info": {"language": "vi"},
        "updated_at": now,
    }
    pool = _FakePool(expected)

    result = await profile_service.get_user_profile("u-123", pool=pool)

    assert result == expected
    assert len(pool.calls) == 1
    query, params, row_factory = pool.calls[0]
    assert "FROM public.user_profile WHERE user_id = %s" in query
    assert params == ("u-123",)
    assert row_factory is dict_row


@pytest.mark.parametrize("user_id", [None, "", "   "])
async def test_get_user_profile_uses_default_user_id_when_missing(
    monkeypatch: pytest.MonkeyPatch,
    user_id: str | None,
) -> None:
    monkeypatch.setattr(profile_service.settings, "DEFAULT_USER_ID", "configured-default")
    pool = _FakePool({"user_id": "configured-default", "timezone": "Asia/Ho_Chi_Minh"})

    result = await profile_service.get_user_profile(user_id, pool=pool)

    assert result["user_id"] == "configured-default"
    assert pool.calls[0][1] == ("configured-default",)


@pytest.mark.parametrize("bad_tz", [None, "", "   "])
async def test_get_user_profile_normalizes_missing_timezone_and_extra_info(
    bad_tz: str | None,
) -> None:
    pool = _FakePool(
        {
            "user_id": "u-1",
            "full_name": "Taylor",
            "timezone": bad_tz,
            "extra_info": None,
        }
    )

    result = await profile_service.get_user_profile("u-1", pool=pool)

    assert result["timezone"] == profile_service.DEFAULT_TIMEZONE
    assert result["extra_info"] == {}
    assert set(result.keys()) == set(profile_service.USER_PROFILE_COLUMNS)


async def test_get_user_profile_returns_fallback_when_not_found(
    caplog: pytest.LogCaptureFixture,
) -> None:
    pool = _FakePool(None)

    with caplog.at_level(logging.WARNING):
        result = await profile_service.get_user_profile("missing-user", pool=pool)

    assert result == {
        "user_id": "missing-user",
        "full_name": None,
        "birth_year": None,
        "occupation_or_school": None,
        "timezone": "Asia/Ho_Chi_Minh",
        "communication_style": None,
        "extra_info": {},
        "updated_at": None,
    }
    assert "missing-user" in caplog.text


@pytest.mark.parametrize(
    "error",
    [RuntimeError("pool broken"), psycopg.OperationalError("connection refused")],
)
async def test_get_user_profile_handles_pooled_db_errors(
    caplog: pytest.LogCaptureFixture,
    error: BaseException,
) -> None:
    pool = _FakePool(connect_error=error)

    with caplog.at_level(logging.WARNING):
        result = await profile_service.get_user_profile("u-err", pool=pool)

    assert result["user_id"] == "u-err"
    assert result["timezone"] == "Asia/Ho_Chi_Minh"
    assert result["extra_info"] == {}
    assert "u-err" in caplog.text


async def test_get_user_profile_standalone_connection_success_and_error(
    monkeypatch: pytest.MonkeyPatch,
    caplog: pytest.LogCaptureFixture,
) -> None:
    monkeypatch.setattr(database_mod, "get_db_pool", lambda: None)
    calls: list[tuple[str, tuple[Any, ...], Any]] = []
    connect_kwargs: list[dict[str, Any]] = []

    async def fake_connect(conninfo: str, **kwargs: Any) -> _FakeConnection:
        connect_kwargs.append({"conninfo": conninfo, **kwargs})
        return _FakeConnection(
            {"user_id": "u-standalone", "communication_style": "direct"},
            calls,
        )

    monkeypatch.setattr(profile_service.psycopg.AsyncConnection, "connect", fake_connect)
    result = await profile_service.get_user_profile("u-standalone")
    assert result["communication_style"] == "direct"
    assert result["timezone"] == "Asia/Ho_Chi_Minh"
    assert connect_kwargs[0]["autocommit"] is True
    assert connect_kwargs[0]["prepare_threshold"] == 0

    async def failing_connect(conninfo: str, **kwargs: Any) -> _FakeConnection:
        raise psycopg.OperationalError("db down")

    monkeypatch.setattr(profile_service.psycopg.AsyncConnection, "connect", failing_connect)
    with caplog.at_level(logging.WARNING):
        fallback = await profile_service.get_user_profile("u-standalone-err")
    assert fallback["user_id"] == "u-standalone-err"
    assert fallback["timezone"] == "Asia/Ho_Chi_Minh"
    assert fallback["extra_info"] == {}
    assert "u-standalone-err" in caplog.text


async def test_get_user_profile_has_no_stale_cache() -> None:
    rows = iter(
        [
            {"user_id": "u-live", "communication_style": "formal"},
            {"user_id": "u-live", "communication_style": "casual"},
        ]
    )
    pool = _FakePool(lambda: next(rows))

    first = await profile_service.get_user_profile("u-live", pool=pool)
    second = await profile_service.get_user_profile("u-live", pool=pool)

    assert first["communication_style"] == "formal"
    assert second["communication_style"] == "casual"
    assert len(pool.calls) == 2


async def test_get_db_pool_lifecycle(monkeypatch: pytest.MonkeyPatch) -> None:
    created_pools: list[Any] = []
    setup_called = False

    class _DummyPool:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            created_pools.append(self)

        async def __aenter__(self) -> "_DummyPool":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            return None

    class _DummySaver:
        def __init__(self, pool: Any) -> None:
            self.pool = pool

        async def setup(self) -> None:
            nonlocal setup_called
            setup_called = True

    monkeypatch.setattr(checkpointer_mod, "AsyncConnectionPool", _DummyPool)
    monkeypatch.setattr(checkpointer_mod, "AsyncPostgresSaver", _DummySaver)

    assert checkpointer_mod.get_db_pool() is None

    async with checkpointer_mod.postgres_checkpointer_lifespan("postgresql://example") as saver:
        assert isinstance(saver, _DummySaver)
        assert setup_called is True
        assert checkpointer_mod.get_db_pool() is created_pools[0]
        assert saver.pool is created_pools[0]

    assert checkpointer_mod.get_db_pool() is None

    with pytest.raises(RuntimeError, match="boom"):
        async with checkpointer_mod.postgres_checkpointer_lifespan("postgresql://example"):
            assert checkpointer_mod.get_db_pool() is created_pools[1]
            raise RuntimeError("boom")

    assert checkpointer_mod.get_db_pool() is None
