import uuid
from typing import Any
from langchain.agents import create_agent
from langchain.agents.middleware import ModelCallLimitMiddleware, ModelRequest, dynamic_prompt, HumanInTheLoopMiddleware 
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command
from app.config.llm import create_llm
from app.config.mcp_manager import mcp_manager
from app.prompts.system import get_save_information_instruction, get_system_instruction
from app.tool.tool_map import LOCAL_TOOLS, MEMORY_TOOLS
from app.tool.user import save_user_information
from app.schemas.chats_schema import Approval


SERVER_PROMPTS: dict[str, list[str]] = {
    "gmail": ["email_guidance"],
}

llm = None
agent = None


def _normalize_content(content: Any) -> str:
    # Chuẩn hóa nội dung trả về (str hoặc list content blocks của Gemini) thành str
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
    return content or " " 


@dynamic_prompt
def dynamic_mcp_prompt(request: ModelRequest) -> str:
    # Bổ sung prompt chuyên biệt của MCP server dựa trên tool đã gọi và tin nhắn user gần nhất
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
        if "gmail" in latest_text or "mail" in latest_text:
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


def init_agent():
    # Khởi tạo model và agent 1 lần trong FastAPI lifespan sau khi MCP kết nối
    global llm, agent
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
                        "description":"send email execution require approval" 
                    }
                },
                interrupt_mode="per_call"    
            )],
        checkpointer=InMemorySaver(),
    )
    return agent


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
        version="v2"
    )
    return await human_in_the_loop(result, thread_id)


async def resume_AI(content: list[Approval], thread_id: str) -> dict:
    if agent is None:
        raise RuntimeError("Agent is not initialized")
    
    resume_payload = {
        approve.interrupt_id: approve.model_dump(exclude={"interrupt_id"}, exclude_none=True) 
        for approve in content
    }
    
    result = await agent.ainvoke(
        Command(resume=resume_payload),
        config={"configurable": {"thread_id": thread_id}},
        version="v2"
    )
    return await human_in_the_loop(result, thread_id)


# seperate ai function for background task about saving user's information
async def save_user_information_ai(content: str):
    active_llm = create_llm()
    memory_llm = active_llm.bind_tools(MEMORY_TOOLS)
    response = await memory_llm.ainvoke([
        {"role": "system", "content": get_save_information_instruction()},
        {"role": "user", "content": content},
    ])
    for call in response.tool_calls or []:
        if call.get("name") == "save_user_information":
            print("memory tool called: save_user_information")
            try:
                await save_user_information.ainvoke(call["args"])
            except Exception as e:
                print(f"[save_user_information_ai] Error: {e}")
