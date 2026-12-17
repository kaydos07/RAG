from typing import Annotated, Literal

import bm25s
from langchain.tools import tool
from langchain_core.documents import Document
from langchain_google_genai import data
from pydantic import Field
from pyvi import ViTokenizer

from app.config.database import supabase
from app.config.llm import embedding

memory_category = Literal[
    "identity",
    "education_credentials",
    "skill_knowledge",
    "project_experience",
    "goals_plan_schedule",
    "personal_life_preference_network",
    "assets_environment_finance"
]
vietnamese_stopword = [
    "và", "hoặc", "nhưng", "mà", "thì", "là", "của", "với", "cho",
    "vì", "bởi", "nên", "nếu", "tuy", "để", "như", "rằng",
    "đã", "đang", "sẽ", "vẫn", "cũng", "cứ", "rất", "lắm",
    "các", "những", "này", "kia", "ấy", "đó", "đây", "đấy", "nọ", "nào",
    "tôi", "mình", "tớ", "tao", "bạn", "cậu", "mày", "nó", "hắn",
    "à", "ạ", "nhé", "nhỉ", "nha", "ơi", "chứ", "vậy", "thôi", "kìa",
    "gì", "đâu"
]


@tool
def save_user_information(
    category: Annotated[memory_category, Field(description="Category of this user information")],
    information: Annotated[str, Field(description="Short 1-2 sentence fact containing exactly 1 unique piece of information about the user")],
):
    """Save new information about user for further task in need."""
    
    try:
        embedded_content = embedding(information, "RETRIEVAL_DOCUMENT")
        (
            supabase.table("user_memories")
            .insert({
                "category": category,
                "content": information,
                "embedding": embedded_content,
            })
            .execute()
        )
        return {"success": True, "message": "successfully save user's information"}
    except Exception as e:
        print(f"[save_user_information] error: {e}")
        return {"success": False, "error": f"Cannot save user's information: {e}"}
    

    
    
#rerank doc result from embedding and BM25 query
def reciprocal_rank_fusion(result_lists, smoothing=60) -> list:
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
    category: Annotated[memory_category, Field(description="Category of this user information")],
    keyword: Annotated[str, Field(description="a key word or phrase related to the needed information")] = "",
    res_limit: Annotated[int, Field(description="max result")] = 6
):
    """
        get user personal information for further task such as answering questi
    """
    try:
        const_k = max(round(res_limit * 1.5), 5)    
        
        docs = (
            supabase.table("user_memories")
                .select("content")
                .eq("category", category)
                .eq("status", "Still true")
                .execute()
        )
        
        if not docs.data:
            return {"success": True, "content": "this category has no valuable content"}
        
        all_docs = [infor.get("content") for infor in docs.data]
        
        if not keyword:
            return {
                "success": True,
                "content": "\n".join([doc for doc in all_docs[:const_k]])
            }

            
        tokenize_docs = bm25s.tokenize(
            [ViTokenizer.tokenize(doc) for doc in all_docs],
            stopwords=vietnamese_stopword, 
            token_pattern=r"(?u)\b\w+\b"
        )
        tokenize_keyword = bm25s.tokenize(
            ViTokenizer.tokenize(keyword),
            stopwords=vietnamese_stopword, 
            token_pattern=r"(?u)\b\w+\b"
        )
        retriever = bm25s.BM25()
        retriever.index(tokenize_docs)
        
        result, score = retriever.retrieve(tokenize_keyword, k = min(const_k, len(all_docs)))
            
        embedded_content = embedding(keyword, "RETRIEVAL_QUERY")
        embedding_query = (
            supabase.rpc("get_personal_information",{
                    "category_query": category,
                    "res_limit": const_k,
                    "embedding_query": embedded_content
                })
                .execute()
        )
        
        embedding_doc = [
            Document(page_content=infor.get("content", "")) 
            for infor in getattr(embedding_query, "data", [])
        ]
        
        BM25_doc = [
            Document(page_content=all_docs[x])
            for x in result[0]
        ]
            
        assemble_retriever = reciprocal_rank_fusion(result_lists=[embedding_doc, BM25_doc])[:res_limit]
        
        return {
            "success": True,
            "content": "\n".join([doc.page_content for doc in assemble_retriever])
        }
    except Exception as e:
        print(f"[get_user_information] error: {e}")
        return {"success": False, "error": f"Cannot get user's information: {e}"}
    
    
@tool
async def get_all_user_information(
    category: Annotated[memory_category, Field(description="Category of this user information")]
):
    """
        get all user personal information belong to a specific category
    """
    try:
        
        docs = (
            supabase.table("user_memories")
                .select("id, content")
                .eq("category", category)
                .eq("status", "Still true")
                .execute()
        )

        if not docs.data:
            return {"success": True, "content": []}

        return {
            "success": True,
            "content": [{ 
                "id": information.get("id"),
                "information": information.get("content")
                } for information in docs.data
            ]
        }
    except Exception as e:
        print(f"[get_all_user_information] error: {e}")
        return {"success": False, "error": f"Cannot get all user's information: {e}"}
    
@tool
async def update_user_information(
    id: Annotated[int, Field(description="target user information id")]
):
    """
        update an user information
        for example: Still true to Not true anymore
        set Not true anymore making the information is not true anymore and will not be use as a reference
    """
    try:
        
        docs = (
            supabase.table("user_memories")
                .update({"status": "Not true anymore"})
                .eq("id", id)
                .execute()
        )

        if not docs.data:
            return {"success": False, "error": f"User information id {id} not found"}

        updated = docs.data[0]
        return {
            "success": True,
            "content": {
                "id": updated.get("id", ""),
                "content": updated.get("content", ""),
                "status": updated.get("status", "")
            }
        }
    except Exception as e:
        print(f"[update_user_information] error: {e}")
        return {"success": False, "error": f"Cannot update user's information: {e}"}
    
