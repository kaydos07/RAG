import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

logger = logging.getLogger(__name__)

_db_pool: AsyncConnectionPool | None = None


def get_db_pool() -> AsyncConnectionPool | None:
    """Return the active AsyncConnectionPool managed by lifespan, if open."""
    return _db_pool


@asynccontextmanager
async def postgres_checkpointer_lifespan(
    database_url: str,
    max_size: int = 10,
) -> AsyncGenerator[AsyncPostgresSaver]:
    """Manage the AsyncConnectionPool and AsyncPostgresSaver lifecycle."""
    global _db_pool
    if not database_url or not database_url.strip():
        raise ValueError("database_url must not be empty")

    pool_opened = False
    try:
        async with AsyncConnectionPool(
            conninfo=database_url,
            max_size=max_size,
            open=False,
            kwargs={"autocommit": True, "prepare_threshold": 0},
        ) as pool:
            pool_opened = True
            _db_pool = pool
            try:
                logger.info(
                    "[checkpointer] PostgreSQL connection pool opened (max_size=%d)",
                    max_size,
                )
                checkpointer = AsyncPostgresSaver(pool)
                await checkpointer.setup()
                logger.info("[checkpointer] AsyncPostgresSaver setup completed")
                yield checkpointer
            finally:
                _db_pool = None
    finally:
        _db_pool = None
        if pool_opened:
            logger.info("[checkpointer] PostgreSQL connection pool closed")
