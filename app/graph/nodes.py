import logging
from collections.abc import Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, SystemMessage
from langgraph.graph import END

from app.prompts.system import get_system_instruction

from .state import AgentState

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 8


async def load_profile(state: AgentState) -> dict[str, Any]:
    """Ensure a default user profile exists and reset step_count for each turn."""
    updates: dict[str, Any] = {"step_count": 0}
    if not state.get("user_profile"):
        updates["user_profile"] = {
            "user_id": state.get("user_id", "default"),
            "timezone": "Asia/Ho_Chi_Minh",
        }
    logger.info("[graph] node=load_profile step_count=0")
    return updates


def make_agent_llm_node(
    llm_with_tools: Any,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Create the main LLM thinking phase with the available tools."""

    async def agent_llm(state: AgentState) -> dict[str, Any]:
        prompt_messages = [SystemMessage(content=get_system_instruction()), *state["messages"]]
        response = await llm_with_tools.ainvoke(prompt_messages)
        next_step = state.get("step_count", 0) + 1
        logger.info("[graph] node=agent_llm step_count=%d", next_step)
        return {"messages": [response], "step_count": next_step}

    return agent_llm


async def max_steps_reached(state: AgentState) -> dict[str, Any]:
    """Return a graceful fallback message when the step limit is hit."""
    logger.warning("[graph] node=max_steps_reached step_count=%d", state.get("step_count", 0))
    return {
        "messages": [
            AIMessage(
                content=(
                    "Em đã chạm giới hạn số bước xử lý cho yêu cầu này nên tạm dừng "
                    "để tránh lặp vô hạn. Thưa master, Ngài hãy chia nhỏ yêu cầu hoặc thử lại nhé."
                )
            )
        ]
    }


def should_continue(state: AgentState) -> str:
    """Route from agent_llm to tool_executor, max_steps_reached, or END."""
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END

    if state.get("step_count", 0) >= MAX_AGENT_STEPS:
        return "max_steps_reached"

    return "tool_executor"
