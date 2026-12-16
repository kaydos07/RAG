import logging
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware, 
    ModelRequest, 
    HumanInTheLoopMiddleware, 
    dynamic_prompt, 
)
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.config.llm import create_llm
from app.config.mcp_manager import mcp_manager
from app.prompts.system import (
    get_background_memory_task_instruction, 
    get_system_instruction, 
)
from app.schemas.chats_schema import Approval
from app.tool.tool_map import LOCAL_TOOLS, MEMORY_TOOLS

logger = logging.getLogger(__name__)

SERVER_PROMPTS: dict[str, list[str]] = {
    "gmail": ["email_guidance"],
}

max_content = 2000
llm = None
agent = None
memory_agent = None


def _normalize_content(content: Any) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for block in content:
            if isinstance(block, str):
                parts.append(block)
            elif isinstance(block, dict):
                if block.get("type") == "text" or ("text" in block and "type" not in block):
                    parts.append(str(block.get("text", "")))
        return "".join(parts)
    return str(content) if content is not None else "" 


    # inject specific prompt base on user request
@dynamic_prompt
def dynamic_mcp_prompt(request: ModelRequest) -> str:
    base_prompt = get_system_instruction()
    messages = request.state.get("messages", [])
    used_servers: set[str] = set()
    latest_human_msg = None

    for msg in messages:
        msg_type = getattr(msg, "type", None)
        if msg_type == "human":
            latest_human_msg = msg
        elif msg_type == "tool":
            tool_name = getattr(msg, "name", None)
            if tool_name and tool_name in mcp_manager.tool_to_server:
                used_servers.add(mcp_manager.tool_to_server[tool_name])
        elif msg_type == "ai":
            for tc in getattr(msg, "tool_calls", None):
                tc_name = tc.get("name") 
                if tc_name and tc_name in mcp_manager.tool_to_server:
                    used_servers.add(mcp_manager.tool_to_server[tc_name])

    if latest_human_msg is not None:
        latest_text = _normalize_content(getattr(latest_human_msg, "content", "")).lower()
        if any(word in latest_text for word in ["mail", "email","gmail", "draft"]):
            used_servers.add("gmail")

    extra_prompts: list[str] = []
    seen_prompts: set[str] = set()
    for server_name in SERVER_PROMPTS:
        if server_name not in used_servers:
            continue
        for prompt_name in SERVER_PROMPTS[server_name]:
            if prompt_name in seen_prompts:
                continue
            cached = mcp_manager.prompt_cache.get(prompt_name)
            if cached:
                extra_prompts.append(cached)
                seen_prompts.add(prompt_name)

    if not extra_prompts:
        return base_prompt
    return base_prompt + "\n" + "\n".join(extra_prompts)

#init model
async def init_agent():
    global llm, agent, memory_agent
    llm = create_llm()
    agent = create_agent(
        model=llm,
        tools=[*LOCAL_TOOLS, *mcp_manager.lc_tools],
        middleware=[
            dynamic_mcp_prompt,
            ModelCallLimitMiddleware(run_limit=8),
            HumanInTheLoopMiddleware(
                interrupt_on={
                    "send_draft": {
                        "allowed_decisions": ["approve", "reject"],
                        "description": "send email execution require approval",
                    }
                },
                interrupt_mode="per_call",
            ),
        ],
        checkpointer=InMemorySaver(),
    )
    memory_agent = create_agent(
        model=llm,
        tools=[*MEMORY_TOOLS],
        system_prompt=get_background_memory_task_instruction(),
        middleware=[
            ModelCallLimitMiddleware(run_limit=5),
        ],
    )


async def human_in_the_loop(response: dict, thread_id: str): 
    interrupts = response.interrupts
    review = []
    if interrupts: 
        for interrupt in interrupts:
            if interrupt.value.get("type") == "tool_approval":
                review.append({
                    "interrupt_id": getattr(interrupt, "id", ""),
                    "name": interrupt.value.get("name", ""),
                    "args":interrupt.value.get("args", "")
                    }  
                )
        return {
            "success": True, 
            "interrupt": True,
            "review": review,
            "thread_id": thread_id
        }
    return {
        "success": True, 
        "interrupt": False,
        "content": _normalize_content(response.value["messages"][-1].content),
        "thread_id": thread_id,
    }


# resolving a chat request
async def invoke_AI(content: str, thread_id: str | None = None) -> dict:
    if agent is None:
        raise RuntimeError("Agent is not initialized")

    tid = thread_id or str(uuid.uuid4())
    result = await agent.ainvoke(
        {"messages": [{"role": "user", "content": content}]},
        config={"configurable": {"thread_id": tid}},
        version="v2",
    )
    return await human_in_the_loop(result, tid)


async def resume_AI(content: list[Approval], thread_id: str) -> dict:
    if agent is None:
        raise RuntimeError("Agent is not initialized")
    if not thread_id or not thread_id.strip():
        raise RuntimeError("thread_id must not be empty")
    if not content:
        raise RuntimeError("Approval list must not be empty")

    state = await agent.aget_state({"configurable": {"thread_id": thread_id}})
    pending_interrupts = getattr(state, "interrupts", None) or ()
    if not pending_interrupts:
        raise ValueError(
            f"Thread '{thread_id}' does not exist or has no pending approval interrupt."
        )

    resume_payload = {
        approve.interrupt_id: approve.model_dump(exclude_none=True)
        for approve in content
    }

    result = await agent.ainvoke(
        Command(resume=resume_payload),
        config={"configurable": {"thread_id": thread_id}},
        version="v2",
    )
    return await human_in_the_loop(result, thread_id)


# seperate ai function for background task about saving user's information
async def save_user_information_ai(content: str):
    if memory_agent is None:
        logger.error("[save_user_information_ai] memory_agent is not initialized")
        return

    try:
        await memory_agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            version="v2",
        )
        logger.info("[save_user_information_ai] memory_agent save information")
    except Exception:
        logger.exception("[save_user_information_ai] Failed to save user information")

