from contextlib import asynccontextmanager

from fastapi import FastAPI, BackgroundTasks

from app.schemas.chats_schema import ChatRequest, Approval

from .config.mcp_manager import mcp_manager
from .services.agent import (
    init_agent, 
    invoke_AI, 
    resume_AI, 
    save_user_information_ai, 
)

@asynccontextmanager
async def lifespan(app: FastAPI):
    try:
        await mcp_manager.connect()
        await init_agent()
        print(f"[MCP] Loaded tools: {[t.name for t in mcp_manager.lc_tools]}")
        yield
    finally:
        await mcp_manager.disconnect()

client = FastAPI(lifespan=lifespan)



@client.post("/AI")
async def answer(req: ChatRequest, background_task: BackgroundTasks):
    response = await invoke_AI(req.content, req.thread_id)
    background_task.add_task(save_user_information_ai, req.content)
    return response 


@client.post("/AI/resume")
async def resume(req: list[Approval], thread_id: str):
    response = await resume_AI(req, thread_id)
    return response 