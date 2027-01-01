import asyncio
import logging
from contextlib import asynccontextmanager

from fastapi import FastAPI, HTTPException
from fastapi.responses import StreamingResponse

from app.schemas.chats_schema import ChatRequest, ResumeRequest

from .config.checkpointer import create_checkpointer
from .config.database import db_pool_lifespan
from .config.mcp_manager import mcp_manager
from .config.settings import settings
from .services.agent import (
    init_agent,
    prepare_chat_stream,
    prepare_resume_stream,
    schedule_memory_extraction,
)
from .services.sse import SSE_HEADERS, stream_agent_events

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
        async with db_pool_lifespan(settings.POSTGRESQL_CNS) as pool:
            checkpointer = await create_checkpointer(pool)
            await init_agent(checkpointer=checkpointer)
            logger.info("[MCP] Loaded tools: %s", [t.name for t in mcp_manager.lc_tools])
            yield
    finally:
        await mcp_manager.disconnect()


client = FastAPI(lifespan=lifespan)


@client.post("/AI")
async def answer(req: ChatRequest):
    if not req.content.strip():
        raise HTTPException(status_code=422, detail="Content must not be empty.")
    try:
        graph, graph_input, config, thread_id = prepare_chat_stream(
            req.content,
            req.thread_id,
            user_id=settings.DEFAULT_USER_ID,
        )
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    async def on_complete():
        schedule_memory_extraction(req.content)

    return StreamingResponse(
        stream_agent_events(
            graph,
            graph_input,
            config=config,
            thread_id=thread_id,
            on_complete=on_complete,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )


@client.post("/AI/resume")
async def resume(req: ResumeRequest):
    if not req.thread_id.strip():
        raise HTTPException(status_code=422, detail="thread_id must not be empty.")
    try:
        graph, command, config, thread_id, last_user_content = await prepare_resume_stream(
            req.thread_id,
            req.decision,
            req.reason,
        )
    except ValueError as e:
        raise HTTPException(status_code=400, detail=str(e)) from e
    except RuntimeError as e:
        raise HTTPException(status_code=503, detail=str(e)) from e

    async def on_complete() -> None:
        if last_user_content:
            schedule_memory_extraction(last_user_content)

    return StreamingResponse(
        stream_agent_events(
            graph,
            command,
            config=config,
            thread_id=thread_id,
            on_complete=on_complete,
        ),
        media_type="text/event-stream",
        headers=SSE_HEADERS,
    )