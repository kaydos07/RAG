from typing import Literal

from pydantic import BaseModel


class ChatRequest(BaseModel):
    content: str
    thread_id: str | None = None


class ResumeRequest(BaseModel):
    thread_id: str
    decision: Literal["approve", "reject"]
    reason: str | None = None
