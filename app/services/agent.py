import asyncio
import logging
import uuid
from typing import Any

from langchain_core.messages import HumanMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.types import Command

from app.config.llm import create_llm
from app.config.mcp_manager import mcp_manager
from app.config.settings import settings
from app.graph import build_main_graph, build_memory_graph
from app.tool.tool_map import LOCAL_TOOLS, MEMORY_TOOLS
from app.utils.extract_text import extract_text

logger = logging.getLogger(__name__)

llm = None
main_graph = None
memory_graph = None
_background_tasks: set[asyncio.Task[Any]] = set()


#init model
async def init_agent(checkpointer: BaseCheckpointSaver):
    global llm, main_graph, memory_graph
    llm = create_llm()
    main_graph = build_main_graph(
        llm=llm,
        tools=[*LOCAL_TOOLS, *mcp_manager.lc_tools],
        checkpointer=checkpointer,
    )
    memory_graph = build_memory_graph(llm=llm, tools=MEMORY_TOOLS)


def prepare_chat_stream(
    content: str,
    thread_id: str | None = None,
    user_id: str | None = None,
) -> tuple[Any, dict[str, Any], dict[str, Any], str]:
    """Validate runtime readiness and build inputs/config before starting SSE."""
    if main_graph is None:
        raise RuntimeError("Main graph is not initialized")

    resolved_user_id = (user_id or "").strip() or settings.DEFAULT_USER_ID
    tid = (thread_id or "").strip() or str(uuid.uuid4())
    config = {"configurable": {"thread_id": tid}}
    graph_input: dict[str, Any] = {
        "messages": [HumanMessage(content=content)],
        "user_id": resolved_user_id,
        "intent": "mixed",
    }
    return main_graph, graph_input, config, tid


def _log_background_task_result(task: asyncio.Task[Any]) -> None:
    _background_tasks.discard(task)
    if task.cancelled():
        return
    exc = task.exception()
    if exc is not None:
        logger.error("[background_task] Memory extraction task failed", exc_info=exc)


def schedule_memory_extraction(content: str) -> None:
    """Schedule memory extraction without delaying the SSE done event."""
    task = asyncio.create_task(_save_user_information_ai(content))
    _background_tasks.add(task) 
    task.add_done_callback(_log_background_task_result)


def _extract_last_human_content(messages: list[Any]) -> str | None:
    for msg in reversed(messages):
        if isinstance(msg, HumanMessage):
            text = extract_text(msg.content).strip()
            return text or None
    return None


async def prepare_resume_stream(
    thread_id: str,
    decision: str,
    reason: str | None = None,
) -> tuple[Any, Command, dict[str, Any], str, str | None]:
    """Validate thread interrupt state and build resume Command before starting SSE."""
    if main_graph is None:
        raise RuntimeError("Main graph is not initialized")

    tid = thread_id.strip()
    if not tid:
        raise ValueError("thread_id must not be empty")

    decision_norm = decision.strip().lower()
    if decision_norm not in ("approve", "reject"):
        raise ValueError(
            f"Invalid decision '{decision}'; expected 'approve' or 'reject'."
        )

    config = {"configurable": {"thread_id": tid}}
    state = await main_graph.aget_state(config)
    pending_interrupts = getattr(state, "interrupts", None)
    if not pending_interrupts:
        raise ValueError(
            f"Thread '{tid}' does not exist or has no pending approval interrupt."
        )

    resume_payload: dict[str, Any] = {"type": decision_norm}
    if reason and reason.strip():
        resume_payload["message"] = reason.strip()

    state_values = getattr(state, "values", None) or {}
    last_user_content = _extract_last_human_content(state_values.get("messages", []))

    return main_graph, Command(resume=resume_payload), config, tid, last_user_content


# seperate ai function for background task about saving user's information
async def _save_user_information_ai(content: str):
    if memory_graph is None:
        logger.error("[_save_user_information_ai] memory_graph is not initialized")
        return

    try:
        await memory_graph.ainvoke(
            {"messages": [HumanMessage(content=content)], "step_count": 0},
        )
        logger.info("[_save_user_information_ai] memory_graph saved information")
    except Exception:
        logger.exception("[_save_user_information_ai] Failed to save user information")

