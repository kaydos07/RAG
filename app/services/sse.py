import asyncio
import json
import logging
from collections.abc import AsyncIterator, Awaitable, Callable
from typing import Any

from langchain_core.messages import AIMessage, AIMessageChunk, ToolMessage
from langgraph.graph.state import CompiledStateGraph
from langgraph.types import Command

logger = logging.getLogger(__name__)

SSE_HEADERS: dict[str, str] = {
    "Cache-Control": "no-cache",
    "X-Accel-Buffering": "no",
    "Connection": "keep-alive",
}


def format_sse(event: str, data: dict[str, Any]) -> str:
    """Serialize an event name and JSON payload into a single SSE frame."""
    json_str = json.dumps(data, ensure_ascii=False)
    return f"event: {event}\ndata: {json_str}\n\n"


def extract_text(content: Any) -> str:
    """Extract plain text from a LangChain message content field."""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts: list[str] = []
        for item in content:
            if isinstance(item, str):
                parts.append(item)
            elif isinstance(item, dict) and item.get("text") is not None:
                parts.append(str(item["text"]))
        return "".join(parts)
    return ""


def normalize_interrupt_actions(raw_actions: Any) -> list[dict[str, Any]]:
    """Normalize hitl_gate interrupt actions to {'tool': ..., 'args': {...}}."""
    if not isinstance(raw_actions, (list, tuple)):
        return []

    normalized: list[dict[str, Any]] = []
    for item in raw_actions:
        if not isinstance(item, dict):
            continue
        tool_name = str(item.get("tool") or item.get("name") or "")
        raw_args = item.get("args")
        args = raw_args if isinstance(raw_args, dict) else {}
        normalized.append({"tool": tool_name, "args": args})
    return normalized


async def stream_agent_events(
    graph: CompiledStateGraph,
    input_or_command: dict[str, Any] | Command,
    *,
    config: dict[str, Any],
    thread_id: str,
    on_complete: Callable[[], Awaitable[Any]] | None = None,
) -> AsyncIterator[str]:
    """Convert LangGraph astream(['messages', 'updates']) chunks into SSE events."""
    interrupted = False
    try:
        async for mode, chunk in graph.astream(
            input_or_command,
            config=config,
            stream_mode=["messages", "updates"],
        ):
            if mode == "messages":
                msg_chunk, metadata = chunk
                if (
                    isinstance(metadata, dict)
                    and metadata.get("langgraph_node") == "agent_llm"
                    and isinstance(msg_chunk, AIMessageChunk)
                ):
                    text = extract_text(msg_chunk.content)
                    if text:
                        yield format_sse("token", {"content": text})
                continue

            if mode != "updates" or not isinstance(chunk, dict):
                continue

            if "__interrupt__" in chunk:
                raw_interrupts = chunk["__interrupt__"]
                items = (
                    raw_interrupts
                    if isinstance(raw_interrupts, (list, tuple))
                    else (raw_interrupts,)
                )
                actions: list[dict[str, Any]] = []
                for item in items:
                    payload = getattr(item, "value", item)
                    if isinstance(payload, dict):
                        actions.extend(normalize_interrupt_actions(payload.get("actions", [])))
                interrupted = True
                yield format_sse("interrupt", {"thread_id": thread_id, "actions": actions})

            for node_name, node_output in chunk.items():
                if node_name == "__interrupt__" or not isinstance(node_output, dict):
                    continue

                if node_name == "load_profile":
                    yield format_sse("status", {"node": "load_profile"})
                elif node_name == "router":
                    yield format_sse(
                        "status",
                        {"node": "router", "intent": node_output.get("intent")},
                    )
                elif node_name == "agent_llm":
                    for msg in node_output.get("messages", []):
                        if isinstance(msg, AIMessage) and msg.tool_calls:
                            for call in msg.tool_calls:
                                yield format_sse(
                                    "tool_start",
                                    {
                                        "tool": call.get("name"),
                                        "args": call.get("args", {}),
                                    },
                                )
                elif node_name == "tool_executor":
                    for msg in node_output.get("messages", []):
                        if isinstance(msg, ToolMessage):
                            status = (
                                "error" if getattr(msg, "status", None) == "error" else "ok"
                            )
                            yield format_sse(
                                "tool_end",
                                {"tool": msg.name, "status": status},
                            )
                elif node_name == "max_steps_reached":
                    yield format_sse("status", {"node": "max_steps_reached"})
                    for msg in node_output.get("messages", []):
                        if isinstance(msg, AIMessage):
                            text = extract_text(msg.content)
                            if text:
                                yield format_sse("token", {"content": text})

        if not interrupted:
            if on_complete is not None:
                await on_complete()
            yield format_sse("done", {"thread_id": thread_id})
    except asyncio.CancelledError:
        raise
    except Exception as exc:
        logger.exception("[sse] Streaming failed for thread_id=%s", thread_id)
        yield format_sse("error", {"code": "UPSTREAM_ERROR", "detail": str(exc)})
