from pydantic import BaseModel


class ChatRequest(BaseModel):
    content: str
    thread_id: str | None = None

class Approval(BaseModel):
    type: str
    message: str = None
