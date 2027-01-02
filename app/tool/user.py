import logging
from collections.abc import Sequence
from typing import Annotated

from langchain.tools import tool
from psycopg.rows import dict_row
from pydantic import Field

from app.config.database import get_db_connection
from app.config.llm import aembedding
from app.schemas.memory import MemoryCategory
from app.utils.vietnamese_fts import tokenize_vietnamese_for_fts

logger = logging.getLogger(__name__)

DEFAULT_RRF_K = 60


def _format_pgvector(values: Sequence[float]) -> str:
    """Format a sequence of floats as a pgvector literal string."""
    return "[" + ",".join(str(float(v)) for v in values) + "]"


@tool
async def save_user_information(
    category: Annotated[MemoryCategory, Field(description="Category of this user information")],
    information: Annotated[
        str,
        Field(
            description=(
                "Short 1-2 sentence fact containing exactly 1 unique piece of information "
                "about the user"
            )
        ),
    ],
):
    """Save new information about user for further task in need."""
    try:
        category_value = MemoryCategory(category).value
        tokenized_content = tokenize_vietnamese_for_fts(information)
        embedded_content = await aembedding(information, "RETRIEVAL_DOCUMENT")
        vector_literal = _format_pgvector(embedded_content)
        async with get_db_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO user_memories (category, content, tokenized_content, embedding) "
                "VALUES (%s, %s, %s, %s::vector)",
                (category_value, information, tokenized_content, vector_literal),
            )
        return {"success": True, "message": "successfully save user's information"}
    except Exception as e:
        logger.exception("[save_user_information] error")
        return {"success": False, "error": f"Cannot save user's information: {e}"}


@tool
async def get_user_information(
    category: Annotated[
        MemoryCategory,
        Field(
            description="""
                                               Exact memory category to search within.
                                               Choose the single most relevant category for the user fact
                                            """
        ),
    ],
    keyword: Annotated[
        str,
        Field(
            description="""
                                Short, focused search phrase or keywords (2-6 words) describing the topic.
                                (e.g., 'nhạc yêu thích', 'email đồng nghiệp', 'ngành học').
                                Do not pass a full conversational sentence.
                            """
        ),
    ] = "",
    res_limit: Annotated[
        int,
        Field(
            ge=1,
            le=20,
            description="Maximum number of matching memory records to return (default: 6).",
        ),
    ] = 6,
):
    """
        Search the user's long-term personal memory within a specific category.
        When to use:
        - Main assistant: Call this whenever personal context, preferences, contacts, background,
        or ongoing plans are needed to personalize an answer or complete a task.
        - Memory worker: Call this BEFORE saving or updating any memory to check whether the same
        or a conflicting fact already exists, preventing duplicates.

        Returns matching active memory records (including their IDs and content), or an empty
        notice if no relevant records exist in that category.
    """
    try:
        category_value = MemoryCategory(category).value
        cleaned_keyword = keyword.strip()

        if not cleaned_keyword:
            async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
                await cur.execute(
                    "SELECT content FROM user_memories "
                    "WHERE category = %s AND status = 'Still true' "
                    "ORDER BY updated_at DESC, id DESC LIMIT %s",
                    (category_value, res_limit),
                )
                rows = await cur.fetchall()

            if not rows:
                return {"success": True, "content": "this category has no valuable content"}
            return {
                "success": True,
                "content": "\n".join(row["content"] for row in rows),
            }

        tokenized_query = tokenize_vietnamese_for_fts(cleaned_keyword)
        embedded_content = await aembedding(cleaned_keyword, "RETRIEVAL_QUERY")
        vector_literal = _format_pgvector(embedded_content)

        async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, category, content, fts_rank, vec_rank, rrf_score "
                "FROM public.hybrid_search_user_memories("
                "query_text => %s, "
                "query_embedding => %s::vector, "
                "category_filter => %s, "
                "match_count => %s, "
                "rrf_k => %s)",
                (tokenized_query, vector_literal, category_value, res_limit, DEFAULT_RRF_K),
            )
            rows = await cur.fetchall()

        if not rows:
            return {"success": True, "content": "this category has no valuable content"}

        return {
            "success": True,
            "content": "\n".join(row.get("content", "") for row in rows),
        }
    except Exception as e:
        logger.exception("[get_user_information] error")
        return {"success": False, "error": f"Cannot get user's information: {e}"}


@tool
async def get_all_user_information(
    category: Annotated[MemoryCategory, Field(description="Category of this user information")],
):
    """
        get all user personal information belong to a specific category
    """
    try:
        category_value = MemoryCategory(category).value
        async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT id, content FROM user_memories WHERE category = %s AND status = 'Still true'",
                (category_value,),
            )
            rows = await cur.fetchall()

        if not rows:
            return {"success": True, "content": []}

        return {
            "success": True,
            "content": [
                {
                    "id": row.get("id"),
                    "information": row.get("content"),
                }
                for row in rows
            ],
        }
    except Exception as e:
        logger.exception("[get_all_user_information] error")
        return {"success": False, "error": f"Cannot get all user's information: {e}"}


@tool
async def update_user_information(
    id: Annotated[int, Field(description="target user information id")],
):
    """
        update an user information
        for example: Still true to Not true anymore
        set Not true anymore making the information is not true anymore and will not be use as a reference
    """
    try:
        async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "UPDATE user_memories SET status = 'Not true anymore' "
                "WHERE id = %s RETURNING id, content, status",
                (id,),
            )
            updated = await cur.fetchone()

        if updated is None:
            return {"success": False, "error": f"User information id {id} not found"}

        return {
            "success": True,
            "content": {
                "id": updated.get("id", ""),
                "content": updated.get("content", ""),
                "status": updated.get("status", ""),
            },
        }
    except Exception as e:
        logger.exception("[update_user_information] error")
        return {"success": False, "error": f"Cannot update user's information: {e}"}
