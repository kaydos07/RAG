from typing import Annotated, Literal
from unicodedata import category
from pydantic import Field
from app.config.database import supabase
from app.config.llm import embedding
from langchain.tools import tool

memory_category = Literal[
    "identity",
    "education and credentials",
    "skill and knowledge",
    "project and experience",
    "goals, plan and  schedule",
    "personal life, preference and network",
    "assets, environment, and Finance"
]


@tool
def save_user_information(
    category: Annotated[memory_category, Field(description="Category of this user information")],
    information: Annotated[str, Field(description="Short 1-2 sentence fact containing exactly 1 unique piece of information about the user")],
):
    """Save new information about user for further task in need."""
    
    try:
        embed_content = embedding(information, "RETRIEVAL_DOCUMENT")
        parent_data_exec = (
            supabase.table("user_memories")
            .insert({
                "category": category,
                "content": information,
                "embedding": embed_content
            })
            .execute()
        )
        return {"success": True, "message": "successfully save user's information"}
    except Exception as e:
        print(f"[save_user_information] error: {e}")
        return {"success": False, "error": f"Cannot save user's information: {e}"}