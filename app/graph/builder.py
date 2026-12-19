from collections.abc import Sequence

from langchain_core.language_models import BaseChatModel
from langchain_core.tools import BaseTool
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, StateGraph
from langgraph.graph.state import CompiledStateGraph
from langgraph.prebuilt import ToolNode

from .nodes import (
    hitl_gate,
    load_profile,
    make_agent_llm_node,
    make_router_node,
    max_steps_reached,
    should_continue,
)
from .state import AgentState


def build_main_graph(
    llm: BaseChatModel,
    tools: Sequence[BaseTool],
    checkpointer: BaseCheckpointSaver,
) -> CompiledStateGraph:
    """Build and compile the core StateGraph for the main personal assistant."""
    tool_list = list(tools)
    llm_with_tools = llm.bind_tools(tool_list)

    graph = StateGraph(AgentState)
    graph.add_node("load_profile", load_profile)
    graph.add_node("router", make_router_node(llm))
    graph.add_node("agent_llm", make_agent_llm_node(llm_with_tools))
    graph.add_node("hitl_gate", hitl_gate)
    graph.add_node("tool_executor", ToolNode(tool_list))
    graph.add_node("max_steps_reached", max_steps_reached)

    graph.add_edge(START, "load_profile")
    graph.add_edge("load_profile", "router")
    graph.add_edge("router", "agent_llm")
    graph.add_conditional_edges(
        "agent_llm",
        should_continue,
        {
            "hitl_gate": "hitl_gate",
            "max_steps_reached": "max_steps_reached",
            END: END,
        },
    )
    graph.add_edge("tool_executor", "agent_llm")
    graph.add_edge("max_steps_reached", END)

    return graph.compile(checkpointer=checkpointer)
