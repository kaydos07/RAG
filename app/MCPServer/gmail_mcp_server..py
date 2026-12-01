from mcp.server.mcpserver import MCPServer
import sys
import base64
from googleapiclient.errors import HttpError
from typing import Annotated
from pydantic import BaseModel, Field
from app.services.google_auth_service import get_google_service

# class Email(BaseModel):
    

mcp = MCPServer("email MCP server")  #v1

def formater(email: dict): 
    
    response = {
        "Success": True,
        "id": email.get("id"),
        "content": email.get("raw")
    }
    return response


@mcp.tool()
async def create_draft(
    content: Annotated[str, Field(description="email content. Must be complies with RFC 2822 ")],
    user_id: Annotated[str, Field(description="User's email")] = "me"
):
    """
        Create a new drafts on the user's primary Google email for further email sent.
    """
    
    encoded_content = base64.urlsafe_b64encode(content.as_bytes()).decode()

    param = {
        "userId": user_id,
        "body":  {
            "message": {
                "raw": encoded_content
            }
        }
    }
    try:
        service = get_google_service("gmail", "v1")
        res = service.users().drafts().create(**param).execute()
        email = formater(res)
        return email
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}

@mcp.prompt()
def email_format():
    """email prompt for email task and work related to email"""
    
    return """
        A email need to be formal and respectful but it should rarely use c1 or c2 vocabulary. 
        It tone msut follow an undergraduate student style.
        The drafts should be written in vietnamese.
        Header should be in capslock
    """



if __name__ == "__main__":
    mcp.run(transport="stdio")