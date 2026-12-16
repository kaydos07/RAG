from contextlib import asynccontextmanager

from fastapi import FastAPI, BackgroundTasks

from app.schemas.chats_schema import ChatRequest, Approval

from .config.mcp_manager import mcp_manager
from .services.agent import (
    init_agent, 
    invoke_AI, 
    resume_AI, 
    save_user_information_ai, 
    browser_AI, 
    distinguish_AI, 
    close_browser
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await mcp_manager.connect()
        await init_agent()
        print(f"[MCP] Loaded tools: {[t.name for t in mcp_manager.lc_tools]}")
        yield
    finally:
        await close_browser()
        await mcp_manager.disconnect()

client = FastAPI(lifespan=lifespan)



@client.post("/AI")
async def answer(req: ChatRequest, background_task: BackgroundTasks):
    response = await distinguish_AI(req.content)
    if response.model == "invoke":
        response = await invoke_AI(req.content, req.thread_id)
    elif response.model == "browser":
        response = await browser_AI(req.content, req.thread_id)
    else: 
        return {
            "success": False,
            "Message": "Error, I can not fullfil your request, Master"
        }
    background_task.add_task(save_user_information_ai, req.content)
    return response 


@client.post("/AI/resume")
async def resume(req: list[Approval], thread_id: str):
    response = await resume_AI(req, thread_id)
    return response 