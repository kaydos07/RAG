from typing import Annotated
from pydantic import Field
from app.config.database import supabase
from app.config.llm import embedding

def save_user_information(
    category: Annotated[str, Field(description="the category of which this information is on")],
    information: Annotated[str, Field(description="short 1 or 2 sentence about this information")]
): 
    """
    Save user's personal information that is not on the database
    """
    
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