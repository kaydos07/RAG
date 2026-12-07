from typing import Annotated
from pydantic import Field
from app.config.database import supabase
from app.config.llm import embedding
from langchain.tools import tool

@tool
def save_user_information(
    category: Annotated[str, Field(description="the category of which this information is on (one of: 'identity', 'education and credentials', 'skill and knowledge', 'project and experience', 'goals, plan and  schedule', 'personal life, preference and nerwork', 'assets, environment, and Finance')")],
    information: Annotated[str, Field(description="short 1 or 2 sentence about this information. This information should only include 1 unique information about user, it should not contain 2 or more information")],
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
    except Exception as e:
        print(f"[save_event] save user's information error: {e}")
        return {"success": False, "error": f"Cannot save user's information: {e}"}
    return {"success": True, "message": "successfully save user's information"}