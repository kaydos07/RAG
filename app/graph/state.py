from typing import Annotated, Any, Literal, TypedDict

from langchain_core.messages import AnyMessage
from langgraph.graph import add_messages


class AgentState(TypedDict):
    """State carried across the main LangGraph agent execution."""

    messages: Annotated[list[AnyMessage], add_messages]
    user_id: str
    user_profile: dict[str, Any]
    intent: Literal["chat", "gmail", "calendar", "memory", "mixed"]
    step_count: int
