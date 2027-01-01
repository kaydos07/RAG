import logging
from collections.abc import Sequence
from typing import Annotated

import bm25s
from langchain.tools import tool
from langchain_core.documents import Document
from psycopg.rows import dict_row
from pydantic import Field
from pyvi import ViTokenizer

from app.config.database import get_db_connection
from app.config.llm import embedding
from app.schemas.memory import MemoryCategory

logger = logging.getLogger(__name__)

vietnamese_stopword = [
    "và", "hoặc", "nhưng", "mà", "thì", "là", "của", "với", "cho",
    "vì", "bởi", "nên", "nếu", "tuy", "để", "như", "rằng",
    "đã", "đang", "sẽ", "vẫn", "cũng", "cứ", "rất", "lắm",
    "các", "những", "này", "kia", "ấy", "đó", "đây", "đấy", "nọ", "nào",
    "tôi", "mình", "tớ", "tao", "bạn", "cậu", "mày", "nó", "hắn",
    "à", "ạ", "nhé", "nhỉ", "nha", "ơi", "chứ", "vậy", "thôi", "kìa",
    "gì", "đâu",
]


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
        embedded_content = embedding(information, "RETRIEVAL_DOCUMENT")
        vector_literal = _format_pgvector(embedded_content)
        async with get_db_connection() as conn, conn.cursor() as cur:
            await cur.execute(
                "INSERT INTO user_memories (category, content, embedding) VALUES (%s, %s, %s::vector)",
                (category_value, information, vector_literal),
            )
        return {"success": True, "message": "successfully save user's information"}
    except Exception as e:
        logger.exception("[save_user_information] error")
        return {"success": False, "error": f"Cannot save user's information: {e}"}


# rerank doc result from embedding and BM25 query
def _reciprocal_rank_fusion(result_lists, smoothing=60) -> list:
    scores, docs_by_key = {}, {}
    for docs in result_lists:
        for rank, doc in enumerate(docs):
            key = doc.page_content
            docs_by_key[key] = doc
            scores[key] = scores.get(key, 0) + 1 / (smoothing + rank)
    ranked = sorted(scores, key=scores.get, reverse=True)
    return [docs_by_key[key] for key in ranked]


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
        const_k = max(round(res_limit * 1.5), 5)

        async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT content FROM user_memories WHERE category = %s AND status = 'Still true'",
                (category_value,),
            )
            rows = await cur.fetchall()

        if not rows:
            return {"success": True, "content": "this category has no valuable content"}

        all_docs = [row["content"] for row in rows]

        if not keyword:
            return {
                "success": True,
                "content": "\n".join(all_docs[:const_k]),
            }

        tokenize_docs = bm25s.tokenize(
            [ViTokenizer.tokenize(doc) for doc in all_docs],
            stopwords=vietnamese_stopword,
            token_pattern=r"(?u)\b\w+\b",
        )
        tokenize_keyword = bm25s.tokenize(
            ViTokenizer.tokenize(keyword),
            stopwords=vietnamese_stopword,
            token_pattern=r"(?u)\b\w+\b",
        )
        retriever = bm25s.BM25()
        retriever.index(tokenize_docs)

        result, _score = retriever.retrieve(tokenize_keyword, k=min(const_k, len(all_docs)))

        embedded_content = embedding(keyword, "RETRIEVAL_QUERY")
        vector_literal = _format_pgvector(embedded_content)
        async with get_db_connection() as conn, conn.cursor(row_factory=dict_row) as cur:
            await cur.execute(
                "SELECT content FROM get_personal_information("
                "category_query => %s, res_limit => %s, embedding_query => %s::vector)",
                (category_value, const_k, vector_literal),
            )
            embedding_rows = await cur.fetchall()

        embedding_doc = [
            Document(page_content=row.get("content", ""))
            for row in embedding_rows
        ]

        bm25_doc = [Document(page_content=all_docs[x]) for x in result[0]]

        assemble_retriever = _reciprocal_rank_fusion(result_lists=[embedding_doc, bm25_doc])[
            :res_limit
        ]

        return {
            "success": True,
            "content": "\n".join(doc.page_content for doc in assemble_retriever),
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
