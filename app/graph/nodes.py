import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.messages import AIMessage, AnyMessage, HumanMessage, SystemMessage, ToolMessage
from langgraph.graph import END
from pydantic import BaseModel

from app.config.mcp_manager import mcp_manager
from app.prompts.system import get_system_instruction, get_router_instruction

from .state import AgentState

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 8




class RouterOutput(BaseModel):
    intent: Literal["chat", "gmail", "calendar", "memory", "mixed"]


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


def make_router_node(
    llm: Any,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Create the intent classification node using structured output."""
    structured_llm = llm.with_structured_output(RouterOutput)

    async def router(state: AgentState) -> dict[str, Any]:
        last_human: HumanMessage = None
        for msg in reversed(state.get("messages", [])):
            if isinstance(msg, HumanMessage):
                last_human = msg
                break

        if last_human is None:
            logger.info("[graph] node=router intent=chat reason=no_human_message")
            return {"intent": "chat"}

        result = await structured_llm.ainvoke(
            [SystemMessage(content=get_router_instruction()), last_human]
        )
        if not isinstance(result, RouterOutput):
            raise ValueError(f"Unexpected router output: {result!r}")

        logger.info("[graph] node=router intent=%s", result.intent)
        return {"intent": result.intent}

    return router


def has_recent_gmail_tool_call(messages: list[AnyMessage], window: int = 10) -> bool:
    """Return True if recent messages include any tool call belonging to Gmail MCP."""
    for msg in messages[-window:]:
        if isinstance(msg, ToolMessage):
            if msg.name and mcp_manager.tool_to_server.get(msg.name) == "gmail":
                return True
        elif isinstance(msg, AIMessage):
            for tc in msg.tool_calls or []:
                tc_name = tc.get("name")
                if tc_name and mcp_manager.tool_to_server.get(tc_name) == "gmail":
                    return True
    return False


async def load_email_guidance() -> str | None:
    """Load email_guidance from MCPManager cache (or fetch if registered)."""
    cached = mcp_manager.prompt_cache.get("email_guidance")
    if cached:
        return cached
    if "email_guidance" in mcp_manager.prompt_to_session:
        return await mcp_manager.get_cached_prompt("email_guidance")
    return None


def make_agent_llm_node(
    llm_with_tools: Any,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Create the main LLM thinking phase with the available tools."""

    async def agent_llm(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        system_prompt = get_system_instruction()
        if state.get("intent") in ("gmail", "mixed") or has_recent_gmail_tool_call(messages):
            guidance = await load_email_guidance()
            if guidance:
                system_prompt = f"{system_prompt}\n{guidance}"
                logger.info("[graph] node=agent_llm injected_prompt=email_guidance")

        prompt_messages = [SystemMessage(content=system_prompt), *messages]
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
