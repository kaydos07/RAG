from jwt import decode
from mcp.server.mcpserver import MCPServer
import sys
from base64 import urlsafe_b64encode, urlsafe_b64decode
from googleapiclient.errors import HttpError
from typing import Annotated
from pydantic import Field
from email.message import EmailMessage
from app.services.google_auth_service import get_google_service

mcp = MCPServer("email MCP server")  #v1

decode 

def formater(email: dict): 
    data = email.get("message").get("payload").get("body").get("data")
    decoded_data = urlsafe_b64decode(data + '=' * (4 - len(data) % 4))
    utf8_data = decoded_data.decode("utf-8")
    to = [x for x in data.get("message").get("payload")]
    response = {
        "Success": True,
        "id": email.get("id"),
        "data": utf8_data
    }
    return response

@mcp.tool()
def create_draft(
    to: Annotated[str, Field(description="Recipient email address")],
    subject: Annotated[str, Field(description="Email subject line")],
    content: Annotated[str, Field(description="Plain-text body content of the email")]
):
    """
        Create a new drafts on user's primary Google email for further email sent.
    """
    try:
        message = EmailMessage()
        
        message.set_content(content)

        message["To"] = to
        message["Subject"] = subject
        
        encoded_message = urlsafe_b64encode(message.as_bytes()).decode()

        param = {
            "userId": "me",
            "body":  {
                "message": {
                    "raw": encoded_message
                }
            }
        }
        
        service = get_google_service("gmail", "v1")
        res = service.users().drafts().create(**param).execute()
        return res
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    
    
@mcp.tool()    
def get_list_drafts(
    maxResults: Annotated[int, Field(description="Maximum draft result")] = 10,
    includeSpamTrash: Annotated[bool, Field(description="whether to include spam and trash email")] = False
):
    """
        get list drafts's id on user's primary Google email.
    """
    try:
        param = {
            "userId": "me",
            "maxResults": maxResults,
            "includeSpamTrash": includeSpamTrash
        }
        
        service = get_google_service("gmail", "v1")
        res = service.users().drafts().list(**param).execute()
        format_res = [{
                "id": x.get(id)
            } for x in res.get("drafts")]
        return res
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}

@mcp.tool()
def get_draft(
    id: Annotated[int, Field(description="target draft id ")],
):
    """
        get a specific draft on user's primary Google email for further email sent.
    """
    try:
        param = {
            "userId": "me",
            "id": id,
            "format": "full"
        }
        
        service = get_google_service("gmail", "v1")
        res = service.users().drafts().get(**param).execute()
        return formater(res)
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in create_drafts: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}

@mcp.prompt()
def email_guidance():
    """email prompt for email task and work related to email"""
    
    return """
        A email need to be formal and respectful but it should rarely use c1 or c2 vocabulary. 
        It tone msut follow an undergraduate student style.
        The drafts should be written in vietnamese.
        Header should be in capslock
    """
