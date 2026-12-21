import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import BackgroundTasks, FastAPI, HTTPException

from app.schemas.chats_schema import Approval, ChatRequest

from .config.checkpointer import postgres_checkpointer_lifespan
from .config.mcp_manager import mcp_manager
from .config.settings import settings
from .services.agent import (
    init_agent,
    invoke_AI,
    resume_AI,
    save_user_information_ai,
)

##visible log info through terminal (AI)
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s | %(levelname)s | %(name)s | %(message)s",
    datefmt="%H:%M:%S",
)

logging.getLogger("httpx").setLevel(logging.WARNING)
logging.getLogger("httpcore").setLevel(logging.WARNING)

logger = logging.getLogger(__name__)


@asynccontextmanager
async def lifespan(app: FastAPI):
    logger.info("[startup] Running event loop: %s", type(asyncio.get_running_loop()).__name__)
    try:
        await mcp_manager.connect()
        async with postgres_checkpointer_lifespan(settings.POSTGRESQL_CNS) as checkpointer:
            await init_agent(checkpointer=checkpointer)
            logger.info("[MCP] Loaded tools: %s", [t.name for t in mcp_manager.lc_tools])
            yield
    finally:
        await mcp_manager.disconnect()


client = FastAPI(lifespan=lifespan)


@client.post("/AI")
async def answer(req: ChatRequest, background_task: BackgroundTasks):
    if not req.content.strip():
        raise HTTPException(status_code=422, detail="Content must not be empty.")
    response = await invoke_AI(req.content, req.thread_id, user_id="default")
    background_task.add_task(save_user_information_ai, req.content)
    return response


@client.post("/AI/resume")
async def resume(req: list[Approval], thread_id: str):
    if not thread_id.strip():
        raise HTTPException(status_code=422, detail="thread_id must not be empty.")
    if not req:
        raise HTTPException(status_code=422, detail="Approval list must not be empty.")
    try:
        return await resume_AI(req, thread_id)
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e