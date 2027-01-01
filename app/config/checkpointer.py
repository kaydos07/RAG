import logging
from collections.abc import AsyncGenerator
from contextlib import asynccontextmanager

from langgraph.checkpoint.postgres.aio import AsyncPostgresSaver
from psycopg_pool import AsyncConnectionPool

from app.config.database import db_pool_lifespan, get_db_pool

logger = logging.getLogger(__name__)

__all__ = [
    "create_checkpointer",
    "get_db_pool",
    "postgres_checkpointer_lifespan",
]


async def create_checkpointer(pool: AsyncConnectionPool) -> AsyncPostgresSaver:
    """Create an AsyncPostgresSaver bound to the shared pool and run setup()."""
    checkpointer = AsyncPostgresSaver(pool)
    await checkpointer.setup()
    logger.info("[checkpointer] AsyncPostgresSaver setup completed")
    return checkpointer


@asynccontextmanager
async def postgres_checkpointer_lifespan(
    database_url: str,
    max_size: int = 10,
) -> AsyncGenerator[AsyncPostgresSaver]:
    """Manage the AsyncConnectionPool and AsyncPostgresSaver lifecycle."""
    async with db_pool_lifespan(
        database_url,
        max_size=max_size,
        pool_cls=AsyncConnectionPool,
    ) as pool:
        checkpointer = await create_checkpointer(pool)
        yield checkpointer
