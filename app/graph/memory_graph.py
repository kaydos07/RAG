import logging
from collections.abc import Awaitable, Callable, Sequence
from typing import Annotated, Any, TypedDict

from langchain_core.language_models import BaseChatModel
from langchain_core.messages import AIMessage, AnyMessage, SystemMessage
from langchain_core.tools import BaseTool
from langgraph.graph import END, START, StateGraph, add_messages
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from app.prompts.system import get_background_memory_task_instruction
from app.tool.tool_map import MEMORY_TOOLS

logger = logging.getLogger(__name__)

MAX_MEMORY_STEPS = 6


class MemoryState(TypedDict):
    """State for the stateless background memory extraction graph."""

    messages: Annotated[list[AnyMessage], add_messages]
    step_count: int


def _make_memory_llm_node(
    llm_with_tools: Any,
) -> Callable[[MemoryState], Awaitable[dict[str, Any]]]:
    """Create the background memory extraction LLM node."""

    async def memory_llm(state: MemoryState) -> dict[str, Any]:
        prompt_messages = [
            SystemMessage(content=get_background_memory_task_instruction()),
            *state.get("messages", []),
        ]
        response = await llm_with_tools.ainvoke(prompt_messages)
        next_step = state.get("step_count", 0) + 1
        logger.info("[memory_graph] node=memory_llm step_count=%d", next_step)
        return {"messages": [response], "step_count": next_step}

    return memory_llm


def _should_continue_memory(state: MemoryState) -> str:
    """Route from memory_llm to memory_tools or END."""
    messages = state.get("messages", [])
    if not messages:
        return END

    last_message = messages[-1]
    if not isinstance(last_message, AIMessage) or not last_message.tool_calls:
        return END

    if state.get("step_count", 0) >= MAX_MEMORY_STEPS:
        logger.warning(
            "[memory_graph] step limit reached step_count=%d; stopping",
            state.get("step_count", 0),
        )
        return END

    return "memory_tools"


def build_memory_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool] = MEMORY_TOOLS,
) -> CompiledStateGraph:
    """Build and compile the stateless background memory StateGraph."""
    tool_list = list(tools)
    llm_with_tools = llm.bind_tools(tool_list)

    graph = StateGraph(MemoryState)
    graph.add_node("memory_llm", _make_memory_llm_node(llm_with_tools))
    graph.add_node("memory_tools", ToolNode(tool_list))

    graph.add_edge(START, "memory_llm")
    graph.add_conditional_edges(
        "memory_llm",
        _should_continue_memory,
        {
            "memory_tools": "memory_tools",
            END: END,
        },
    )
    graph.add_edge("memory_tools", "memory_llm")

    return graph.compile()
