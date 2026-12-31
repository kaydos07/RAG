import json
import logging
from collections.abc import Mapping
from typing import Any

import psycopg
from psycopg.rows import dict_row
from psycopg_pool import AsyncConnectionPool

from app.config.checkpointer import get_db_pool
from app.config.settings import settings

logger = logging.getLogger(__name__)

DEFAULT_TIMEZONE = "Asia/Ho_Chi_Minh"
USER_PROFILE_COLUMNS: tuple[str, ...] = (
    "user_id",
    "full_name",
    "birth_year",
    "occupation_or_school",
    "timezone",
    "communication_style",
    "extra_info",
    "updated_at",
)
_SELECT_USER_PROFILE_SQL = (
    f"SELECT {', '.join(USER_PROFILE_COLUMNS)} FROM public.user_profile WHERE user_id = %s"
)


def normalize_user_profile(raw: Mapping[str, Any] | None, user_id: str) -> dict[str, Any]:
    """Normalize a raw DB row (or None) into a safe 8-key user_profile dict."""
    data = raw or {}

    raw_user_id = data.get("user_id")
    resolved_user_id = (
        raw_user_id.strip() if isinstance(raw_user_id, str) and raw_user_id.strip() else user_id
    )

    raw_timezone = data.get("timezone")
    timezone = (
        raw_timezone.strip()
        if isinstance(raw_timezone, str) and raw_timezone.strip()
        else DEFAULT_TIMEZONE
    )

    raw_extra = data.get("extra_info")
    extra_info: dict[str, Any]
    if isinstance(raw_extra, Mapping):
        extra_info = dict(raw_extra)
    elif isinstance(raw_extra, str):
        try:
            parsed = json.loads(raw_extra)
        except json.JSONDecodeError:
            logger.warning(
                "[user_profile] Invalid JSON in extra_info for user_id=%s; defaulting to {}",
                resolved_user_id,
            )
            extra_info = {}
        else:
            extra_info = dict(parsed) if isinstance(parsed, Mapping) else {}
    else:
        extra_info = {}

    return {
        "user_id": resolved_user_id,
        "full_name": data.get("full_name"),
        "birth_year": data.get("birth_year"),
        "occupation_or_school": data.get("occupation_or_school"),
        "timezone": timezone,
        "communication_style": data.get("communication_style"),
        "extra_info": extra_info,
        "updated_at": data.get("updated_at"),
    }


async def _fetch_profile_row(
    conn: psycopg.AsyncConnection[Any],
    user_id: str,
) -> Mapping[str, Any] | None:
    async with conn.cursor(row_factory=dict_row) as cur:
        await cur.execute(_SELECT_USER_PROFILE_SQL, (user_id,))
        return await cur.fetchone()


async def get_user_profile(
    user_id: str | None = None,
    *,
    pool: AsyncConnectionPool | None = None,
) -> dict[str, Any]:
    """Fetch the latest user_profile row asynchronously without in-memory caching."""
    resolved_user_id = (user_id or "").strip() or settings.DEFAULT_USER_ID
    active_pool = pool if pool is not None else get_db_pool()

    try:
        if active_pool is not None:
            async with active_pool.connection() as conn:
                row = await _fetch_profile_row(conn, resolved_user_id)
        else:
            async with await psycopg.AsyncConnection.connect(
                settings.POSTGRESQL_CNS,
                autocommit=True,
                prepare_threshold=0,
            ) as conn:
                row = await _fetch_profile_row(conn, resolved_user_id)
    except Exception as exc:
        logger.warning(
            "[user_profile] Failed to load profile for user_id=%s; using fallback: %s",
            resolved_user_id,
            exc,
        )
        return normalize_user_profile(None, resolved_user_id)

    if row is None:
        logger.warning(
            "[user_profile] Profile not found for user_id=%s; using fallback",
            resolved_user_id,
        )
        return normalize_user_profile(None, resolved_user_id)

    return normalize_user_profile(row, resolved_user_id)
