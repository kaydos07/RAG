import logging
import uuid
from typing import Any

from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware
from langchain_core.messages import HumanMessage
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from app.config.llm import create_llm
from app.config.mcp_manager import mcp_manager
from app.graph import build_main_graph
from app.prompts.system import get_background_memory_task_instruction
from app.schemas.chats_schema import Approval
from app.tool.tool_map import LOCAL_TOOLS, MEMORY_TOOLS

logger = logging.getLogger(__name__)

llm = None
main_graph = None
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


#init model
async def init_agent():
    global llm, main_graph, memory_agent
    llm = create_llm()
    main_graph = build_main_graph(
        llm=llm,
        tools=[*LOCAL_TOOLS, *mcp_manager.lc_tools],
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
async def invoke_AI(content: str, thread_id: str | None = None, user_id: str = "default") -> dict:
    if main_graph is None:
        raise RuntimeError("Main graph is not initialized")

    tid = thread_id or str(uuid.uuid4())
    result = await main_graph.ainvoke(
        {
            "messages": [HumanMessage(content=content)],
            "user_id": user_id,
            "intent": "mixed",
        },
        config={"configurable": {"thread_id": tid}},
        version="v2",
    )
    return await human_in_the_loop(result, tid)


async def resume_AI(content: list[Approval], thread_id: str) -> dict:
    if main_graph is None:
        raise RuntimeError("Main graph is not initialized")
    if not thread_id or not thread_id.strip():
        raise RuntimeError("thread_id must not be empty")
    if not content:
        raise RuntimeError("Approval list must not be empty")

    pending_interrupts = (
        await main_graph.aget_state({"configurable": {"thread_id": thread_id}})
    ).interrupts or ()
    if not pending_interrupts:
        raise ValueError(
            f"Thread '{thread_id}' does not exist or has no pending approval interrupt."
        )

    resume_payload = {
        approve.interrupt_id: approve.model_dump(exclude_none=True)
        for approve in content
    }

    result = await main_graph.ainvoke(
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

