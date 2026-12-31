import logging
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from langchain_core.messages import (
    AIMessage,
    AnyMessage,
    HumanMessage,
    SystemMessage,
    ToolMessage,
    trim_messages,
)
from langgraph.graph import END
from langgraph.types import Command, interrupt
from pydantic import BaseModel

from app.config.mcp_manager import mcp_manager
from app.config.settings import settings
from app.prompts.system import get_router_instruction, get_system_instruction
from app.services.user_profile import get_user_profile

from .state import AgentState

logger = logging.getLogger(__name__)

MAX_AGENT_STEPS = 8
MAX_CONTEXT_TOKENS = 12000
SENSITIVE_TOOLS = {"send_draft", "delete_event"}




class RouterOutput(BaseModel):
    intent: Literal["chat", "gmail", "calendar", "memory", "mixed"]


async def load_profile(state: AgentState) -> dict[str, Any]:
    """Always reload the latest user profile from DB and reset step_count for each turn."""
    resolved_user_id = (state.get("user_id") or "").strip() or settings.DEFAULT_USER_ID
    profile = await get_user_profile(resolved_user_id)
    logger.info("[graph] node=load_profile user_id=%s step_count=0", resolved_user_id)
    return {
        "step_count": 0,
        "user_id": resolved_user_id,
        "user_profile": profile,
    }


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


def _has_recent_gmail_tool_call(messages: list[AnyMessage], window: int = 10) -> bool:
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


async def _load_email_guidance() -> str | None:
    """Load email_guidance from MCPManager cache (or fetch if registered)."""
    cached = mcp_manager.prompt_cache.get("email_guidance")
    if cached:
        return cached
    if "email_guidance" in mcp_manager.prompt_to_session:
        return await mcp_manager.get_cached_prompt("email_guidance")
    return None


def _sanitize_tool_pairs(messages: list[AnyMessage]) -> list[AnyMessage]:
    """Drop orphan ToolMessages and AIMessages with incomplete ToolMessage pairs."""
    prefix: list[AnyMessage] = []
    idx = 0
    while isinstance(messages[idx], SystemMessage):
        prefix.append(messages[idx])
        idx += 1

    conv = messages[idx:]
    cleaned: list[AnyMessage] = []
    i = 0
    while i < len(conv):
        msg = conv[i]
        if isinstance(msg, AIMessage) and msg.tool_calls:
            expected_ids = {tc["id"] for tc in msg.tool_calls if tc["id"]}
            j = i + 1
            matched_tool_msgs: list[ToolMessage] = []
            matched_ids: set[str] = set()
            while j < len(conv) and isinstance(conv[j], ToolMessage):
                tool_msg = conv[j]
                if tool_msg.tool_call_id in expected_ids:
                    matched_tool_msgs.append(tool_msg)
                    matched_ids.add(tool_msg.tool_call_id)
                j += 1

            if expected_ids and matched_ids == expected_ids:
                cleaned.append(msg)
                cleaned.extend(matched_tool_msgs)
            else:
                logger.warning(
                    "[graph] node=agent_llm dropped incomplete tool_calls "
                    "expected=%s matched=%s",
                    expected_ids,
                    matched_ids,
                )
            i = j
        elif isinstance(msg, ToolMessage):
            logger.warning(
                "[graph] node=agent_llm dropped orphan ToolMessage tool_call_id=%s",
                msg.tool_call_id,
            )
            i += 1
        else:
            cleaned.append(msg)
            i += 1

    return [*prefix, *cleaned]


def _prepare_model_messages(
    system_msg: SystemMessage,
    history: list[AnyMessage],
    max_tokens: int = MAX_CONTEXT_TOKENS,
) -> list[AnyMessage]:
    """Build a token-bounded, tool-pair-prevention message list without modifying state history."""
    raw_messages: list[AnyMessage] = [system_msg, *history]
    trimmed = trim_messages(
        raw_messages,
        max_tokens=max_tokens,
        token_counter="approximate",
        strategy="last",
        start_on="human",
        include_system=True,
        allow_partial=False,
    )

    if history and all(isinstance(m, SystemMessage) for m in trimmed):
        last_human_idx = next(
            (i for i in range(len(history) - 1, -1, -1) if isinstance(history[i], HumanMessage)),
            None,
        )
        if last_human_idx is not None:
            trimmed = [system_msg, *history[last_human_idx:]]
        else:
            trimmed = [system_msg, *history[-1:]]

    prepared = _sanitize_tool_pairs(trimmed)
    if len(prepared) < len(raw_messages):
        logger.info(
            "[graph] node=agent_llm context_trimmed original=%d prepared=%d max_tokens=%d",
            len(raw_messages),
            len(prepared),
            max_tokens,
        )
    return prepared


def make_agent_llm_node(
    llm_with_tools: Any,
) -> Callable[[AgentState], Awaitable[dict[str, Any]]]:
    """Create the main LLM thinking phase with the available tools."""

    async def agent_llm(state: AgentState) -> dict[str, Any]:
        messages = state.get("messages", [])
        system_prompt = get_system_instruction(profile=state.get("user_profile"))
        if state.get("intent") in ("gmail", "mixed") or _has_recent_gmail_tool_call(messages):
            guidance = await _load_email_guidance()
            if guidance:
                system_prompt = f"{system_prompt}\n{guidance}"
                logger.info("[graph] node=agent_llm injected_prompt=email_guidance")

        prompt_messages = _prepare_model_messages(
            SystemMessage(content=system_prompt),
            messages,
            MAX_CONTEXT_TOKENS,
        )
        response = await llm_with_tools.ainvoke(prompt_messages)
        next_step = state.get("step_count", 0) + 1
        logger.info("[graph] node=agent_llm step_count=%d", next_step)
        return {"messages": [response], "step_count": next_step}

    return agent_llm


def hitl_gate(state: AgentState) -> Command[Literal["tool_executor", "agent_llm"]]:
    """Pause execution via native interrupt() when sensitive tools are requested."""
    messages = state.get("messages", [])
    if not messages or not isinstance(messages[-1], AIMessage) or not messages[-1].tool_calls:
        return Command(goto="agent_llm")

    tool_calls = messages[-1].tool_calls
    sensitive_actions = [
        {
            "id": tc.get("id", ""),
            "name": tc.get("name", ""),
            "args": tc.get("args", {}),
        }
        for tc in tool_calls
        if tc.get("name") in SENSITIVE_TOOLS
    ]
    if not sensitive_actions:
        return Command(goto="tool_executor")

    logger.info(
        "[graph] node=hitl_gate interrupt_required tools=%s",
        [action["name"] for action in sensitive_actions],
    )
    decision = interrupt(
        {
            "type": "tool_approval",
            "actions": sensitive_actions,
        }
    )

    if isinstance(decision, dict):
        decision_type = str(decision.get("type", "")).strip().lower()
        reason = decision.get("message")
    else:
        decision_type = str(decision).strip().lower()
        reason = None

    if decision_type == "approve":
        logger.info("[graph] node=hitl_gate decision=approve")
        return Command(goto="tool_executor")

    reason_suffix = f" Lý do: {reason}" if reason else "Lý do: hành động bị từ chối"
    rejected_msgs = [
        ToolMessage(
            content=(
                f"Người dùng đã từ chối thực hiện hành động '{tc.get('name', '')}'."
                f"{reason_suffix} Tuyệt đối không tự ý thực hiện lại hành động này "
                "trừ khi người dùng yêu cầu mới."
            ),
            name=tc.get("name", ""),
            tool_call_id=tc.get("id", ""),
        )
        for tc in tool_calls
    ]
    logger.info("[graph] node=hitl_gate decision=reject count=%d", len(rejected_msgs))
    return Command(update={"messages": rejected_msgs}, goto="agent_llm")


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
    """Route from agent_llm to hitl_gate, max_steps_reached, or END."""
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END

    if state.get("step_count", 0) >= MAX_AGENT_STEPS:
        return "max_steps_reached"

    return "hitl_gate"
