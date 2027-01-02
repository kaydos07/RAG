import asyncio

from google import genai
from google.genai import types
from langchain.chat_models import init_chat_model

from .settings import settings


def create_llm():
    # Khởi tạo model độc lập nhà cung cấp với API key từ settings
    return init_chat_model(
        model=f"google_genai:{settings.MODEL_NAME}",
        api_key=settings.MODEL_API_KEY,
    )


embedding_client = genai.Client(api_key=settings.MODEL_API_KEY)
model_name = settings.EMBEDDING_MODEL_NAME


def embedding(content: str | list[str], task_type: str):
    res = embedding_client.models.embed_content(
        model=model_name,
        contents=content,
        config=types.EmbedContentConfig(
            output_dimensionality=1536,
            task_type=task_type                              #RETRIEVAL_DOCUMENT, RETRIEVAL_QUERY
        )
    )
    if isinstance(content, str):
        return res.embeddings[0].values
    return [emb.values for emb in res.embeddings]


async def aembedding(
    content: str | list[str],
    task_type: str,
) -> list[float] | list[list[float]]:
    """Run synchronous Google GenAI embedding in a worker thread."""
    return await asyncio.to_thread(embedding, content, task_type)
