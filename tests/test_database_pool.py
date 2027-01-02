import ast
import importlib
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import pytest

import app.config.checkpointer as checkpointer_mod
import app.config.database as database_mod
from app.config.settings import Settings


def test_settings_ignores_legacy_supabase_env_vars() -> None:
    assert "SUPABASE_URL" not in Settings.model_fields
    assert "SUPABASE_KEY" not in Settings.model_fields

    cfg = Settings(
        _env_file=None,
        MODEL_API_KEY="k",
        MODEL_NAME="m",
        EMBEDDING_MODEL_NAME="e",
        POSTGRESQL_CNS="postgresql://x",
        SUPABASE_URL="https://legacy",
        SUPABASE_KEY="legacy-key",
    )
    assert cfg.DEFAULT_USER_ID == "default"
    assert not hasattr(cfg, "SUPABASE_URL")
    assert not hasattr(cfg, "SUPABASE_KEY")


def test_database_module_has_no_supabase_dependency() -> None:
    source = Path(database_mod.__file__).read_text(encoding="utf-8")
    tree = ast.parse(source)

    imported_names: list[str] = []
    for node in ast.walk(tree):
        if isinstance(node, ast.Import):
            imported_names.extend(alias.name for alias in node.names)
        elif isinstance(node, ast.ImportFrom) and node.module:
            imported_names.append(node.module)

    assert not any(name == "supabase" or name.startswith("supabase.") for name in imported_names)

    reloaded = importlib.reload(database_mod)
    assert not hasattr(reloaded, "supabase")
    assert not hasattr(reloaded, "_LazySupabaseClient")
    assert reloaded.get_db_pool() is None


async def test_db_pool_lifespan_opens_exposes_and_cleans_up_on_exit_and_error(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    created_pools: list[Any] = []

    class _DummyPool:
        def __init__(self, **kwargs: Any) -> None:
            self.kwargs = kwargs
            self.entered = False
            self.exited = False
            created_pools.append(self)

        async def __aenter__(self) -> "_DummyPool":
            self.entered = True
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            self.exited = True
            return None

    monkeypatch.setattr(database_mod, "AsyncConnectionPool", _DummyPool)

    assert database_mod.get_db_pool() is None

    async with database_mod.db_pool_lifespan("postgresql://example", max_size=7) as pool:
        assert pool is created_pools[0]
        assert pool.entered is True
        assert pool.exited is False
        assert pool.kwargs == {
            "conninfo": "postgresql://example",
            "max_size": 7,
            "open": False,
            "kwargs": {"autocommit": True, "prepare_threshold": 0},
        }
        assert database_mod.get_db_pool() is pool

    assert created_pools[0].exited is True
    assert database_mod.get_db_pool() is None

    with pytest.raises(RuntimeError, match="boom"):
        async with database_mod.db_pool_lifespan("postgresql://example") as pool:
            assert pool is created_pools[1]
            assert database_mod.get_db_pool() is pool
            raise RuntimeError("boom")

    assert created_pools[1].exited is True
    assert database_mod.get_db_pool() is None

    with pytest.raises(ValueError, match="database_url"):
        async with database_mod.db_pool_lifespan("   "):
            pass


async def test_get_db_connection_uses_shared_pool_when_open(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    pool_conn = object()
    pool_entered = False
    pool_exited = False
    fallback_called = False

    class _DummyPool:
        @asynccontextmanager
        async def connection(self) -> Any:
            nonlocal pool_entered, pool_exited
            pool_entered = True
            try:
                yield pool_conn
            finally:
                pool_exited = True

    async def unexpected_connect(*args: Any, **kwargs: Any) -> Any:
        nonlocal fallback_called
        fallback_called = True
        raise AssertionError("Standalone connect should not be called when pool is open")

    monkeypatch.setattr(database_mod, "_db_pool", _DummyPool())
    monkeypatch.setattr(database_mod.psycopg.AsyncConnection, "connect", unexpected_connect)

    async with database_mod.get_db_connection() as conn:
        assert conn is pool_conn
        assert pool_entered is True
        assert pool_exited is False

    assert pool_exited is True
    assert fallback_called is False


async def test_get_db_connection_falls_back_when_pool_is_none(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    connect_calls: list[dict[str, Any]] = []
    closed_flags: list[bool] = []

    class _DummyConn:
        def __init__(self) -> None:
            self.closed = False

        async def __aenter__(self) -> "_DummyConn":
            return self

        async def __aexit__(self, exc_type: Any, exc: Any, tb: Any) -> None:
            self.closed = True
            closed_flags.append(True)
            return None

    async def fake_connect(conninfo: str, **kwargs: Any) -> _DummyConn:
        connect_calls.append({"conninfo": conninfo, **kwargs})
        return _DummyConn()

    monkeypatch.setattr(database_mod, "_db_pool", None)
    monkeypatch.setattr(database_mod.settings, "POSTGRESQL_CNS", "postgresql://fallback-db")
    monkeypatch.setattr(database_mod.psycopg.AsyncConnection, "connect", fake_connect)

    async with database_mod.get_db_connection() as conn:
        assert isinstance(conn, _DummyConn)
        assert conn.closed is False

    assert len(connect_calls) == 1
    assert connect_calls[0] == {
        "conninfo": "postgresql://fallback-db",
        "autocommit": True,
        "prepare_threshold": 0,
    }
    assert closed_flags == [True]


async def test_create_checkpointer_initializes_and_runs_setup(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    fake_pool = object()
    setup_calls = 0

    class _DummySaver:
        def __init__(self, pool: Any) -> None:
            self.pool = pool

        async def setup(self) -> None:
            nonlocal setup_calls
            setup_calls += 1

    monkeypatch.setattr(checkpointer_mod, "AsyncPostgresSaver", _DummySaver)

    saver = await checkpointer_mod.create_checkpointer(fake_pool)  # type: ignore[arg-type]

    assert isinstance(saver, _DummySaver)
    assert saver.pool is fake_pool
    assert setup_calls == 1
