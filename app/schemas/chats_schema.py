from typing import Literal

from pydantic import BaseModel


class ChatRequest(BaseModel):
    content: str
    thread_id: str | None = None

class Approval(BaseModel):
    interrupt_id: str
    type: str
    message: str = None
    
class Distinguish(BaseModel):
    model: Literal["invoke", "browser"]