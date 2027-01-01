import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager
from typing import Any

import psycopg
from psycopg_pool import AsyncConnectionPool

from .settings import settings

logger = logging.getLogger(__name__)

_db_pool: AsyncConnectionPool | None = None


def get_db_pool() -> AsyncConnectionPool | None:
    """Return the active shared AsyncConnectionPool managed by lifespan, if open."""
    return _db_pool


@asynccontextmanager
async def db_pool_lifespan(
    database_url: str,
    max_size: int = 10,
    *,
    pool_cls: type[AsyncConnectionPool] | None = None,
) -> AsyncGenerator[AsyncConnectionPool]:
    """Manage the shared AsyncConnectionPool lifecycle."""
    global _db_pool
    if not database_url or not database_url.strip():
        raise ValueError("database_url must not be empty")

    pool_factory = pool_cls or AsyncConnectionPool
    pool_opened = False
    try:
        async with pool_factory(
            conninfo=database_url,
            max_size=max_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            pool_opened = True
            _db_pool = pool
            try:
                logger.info(
                    "[database] PostgreSQL connection pool opened (max_size=%d)",
                    max_size,
                )
                yield pool
            finally:
                _db_pool = None
    finally:
        _db_pool = None
        if pool_opened:
            logger.info("[database] PostgreSQL connection pool closed")


@asynccontextmanager
async def get_db_connection() -> AsyncGenerator[psycopg.AsyncConnection[Any]]:
    """Yield an async psycopg connection from the shared pool or a short-lived fallback."""
    active_pool = get_db_pool()
    if active_pool is not None:
        async with active_pool.connection() as conn:
            yield conn
        return

    async with await psycopg.AsyncConnection.connect(
        settings.POSTGRESQL_CNS,
        autocommit=True,
        prepare_threshold=0,
    ) as conn:
        yield conn


# Temporary lazy proxy - remove in T-03
class _LazySupabaseClient:
    """Defer sync Supabase client initialization until first attribute access."""

    def __init__(self) -> None:
        self._client: Any | None = None

    def _get_client(self) -> Any:
        if self._client is None:
            from supabase import create_client

            self._client = create_client(settings.SUPABASE_URL, settings.SUPABASE_KEY)
        return self._client

    def __getattr__(self, name: str) -> Any:
        return getattr(self._get_client(), name)


# Temporary lazy proxy - remove in T-03
supabase: Any = _LazySupabaseClient()
