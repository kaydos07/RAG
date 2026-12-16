import traceback
import uuid
from collections.abc import Callable
from pathlib import Path
from typing import Any

from langchain.agents import create_agent
from deepagents import create_deep_agent
from langchain.agents.middleware import (
    ModelCallLimitMiddleware, 
    ModelRequest, 
    dynamic_prompt, 
    HumanInTheLoopMiddleware, 
    wrap_tool_call
)
from langchain.messages import ToolMessage
from langchain.tools.tool_node import ToolCallRequest
from langchain_stagehand import StagehandMiddleware
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from stagehand import Stagehand, local_browser

from app.config.llm import create_llm
from app.config.mcp_manager import mcp_manager
from app.prompts.system import (
    get_background_memory_task_instruction, 
    get_system_instruction, 
    get_distinguish_instruction, 
    get_deep_prompt
)
from app.schemas.chats_schema import Approval, Distinguish
from app.tool.tool_map import LOCAL_TOOLS, MEMORY_TOOLS


SERVER_PROMPTS: dict[str, list[str]] = {
    "gmail": ["email_guidance"],
}

max_content = 2000
llm = None
agent = None
deep_agent = None
browser = None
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

@wrap_tool_call 
async def tool_request_formatter(request: ToolCallRequest, handler: Callable[[ToolCallRequest], ToolMessage]):
    message = await handler(request)
    try:
        if request[0]["name"] == "snapshot" and len(message.content) > max_content: 
            return message.model_copy(update={"content": message.content[:max_content]})
        else:
            return message
    except Exception as e:
        print(f"[tool_request_formatter Middleware] Error: {e}")


#init model
async def init_agent():
    global llm, agent, memory_agent, deep_agent, browser
    llm = create_llm()
    try: 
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
                            "description":"send email execution require approval" 
                        }
                    },
                    interrupt_mode="per_call"    
                )],
            checkpointer=InMemorySaver(),
        )
        memory_agent = create_agent(
            model=llm,
            tools=[*MEMORY_TOOLS],
            system_prompt=get_background_memory_task_instruction(),
            middleware=[
                ModelCallLimitMiddleware(run_limit=5),
            ]
        )
        profile_dir = Path("browser_profile").resolve()
        browser = await local_browser.launch(
            headless=False,
            user_data_dir=str(profile_dir)
        )
        stagehand = await Stagehand.create(browser=browser)
        deep_agent = create_deep_agent(
            model=llm,
            system_prompt=get_deep_prompt(),
            middleware=[
                tool_request_formatter,
                StagehandMiddleware(stagehand=stagehand),   
                ModelCallLimitMiddleware(run_limit=8)
            ],
            checkpointer=InMemorySaver()
        )
    except Exception as e:
        print(f"[init_agent] Error ({type(e).__name__}): {e!r}")
        traceback.print_exc()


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

async def distinguish_AI(content: str) -> dict:
    agent = llm.with_structured_output(Distinguish)
    try: 
        result = await agent.ainvoke(
            [
                    {
                        "role": "system",
                        "content": get_distinguish_instruction()
                    },
                    {
                        "role": "user",
                        "content": content
                    }
                ]
        )
        return result
    except Exception as e:
        print(f"[invoke_AI] Error: {e}")


# resolving a chat request
async def invoke_AI(content: str, thread_id: str | None = None) -> dict:
    tid = thread_id or str(uuid.uuid4())
    try: 
        result = await agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            config={"configurable": {"thread_id": tid}},
            version="v2"
        )
        return await human_in_the_loop(result, tid)
    except Exception as e:
        print(f"[invoke_AI] Error: {e}")


async def browser_AI(content: str, thread_id: str) -> str:
    if deep_agent is None:
        return {"success": False, "message": "deep_agent is not created"}
    print("using browser")
    tid = thread_id or str(uuid.uuid4())

    result = await deep_agent.ainvoke(
        {
            "messages": [
                {
                    "role": "user",
                    "content": (
                        f"{content}\n\n"
                    ),
                }
            ]
        },
        version="v2",
        config={"configurable": {"thread_id": tid}}
    )
    
    print(result)
    
    return await human_in_the_loop(result, tid)

async def close_browser():
    global browser
    if browser:
        try:
            await browser.close()
        except Exception as e:
            print(f"[close_agent] Browser close error: {e}")

async def resume_AI(content: list[Approval], thread_id: str) -> dict:
    if agent is None:
        raise RuntimeError("Agent is not initialized")
         
    resume_payload = {
        approve.interrupt_id: approve.model_dump(exclude={"interrupt_id"}, exclude_none=True) 
        for approve in content
    }
    
    if await deep_agent.aget_state({"configurable": {"thread_id": thread_id}}).interrupts:
        result = await deep_agent.ainvoke(
                Command(resume=resume_payload),
                config={"configurable": {"thread_id": thread_id}},
                version="v2"
            )
    else:
        result = await agent.ainvoke(
            Command(resume=resume_payload),
            config={"configurable": {"thread_id": thread_id}},
            version="v2"
        )
    return await human_in_the_loop(result, thread_id)




# seperate ai function for background task about saving user's information
async def save_user_information_ai(content: str):
    try: 
        await memory_agent.ainvoke(
            {"messages": [{"role": "user", "content": content}]},
            version="v2"
        )
    except Exception as e:
        print(f"[save_user_information_ai] Error: {e}")

