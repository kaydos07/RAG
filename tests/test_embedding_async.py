import asyncio
import threading
import time
from types import SimpleNamespace
from typing import Any

import pytest

import app.config.llm as llm_mod


async def test_aembedding_runs_in_worker_thread_and_forwards_config(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    loop_thread_id = threading.get_ident()
    recorded_calls: list[dict[str, Any]] = []

    def fake_embed_content(*, model: str, contents: Any, config: Any) -> Any:
        recorded_calls.append(
            {
                "thread_id": threading.get_ident(),
                "model": model,
                "contents": contents,
                "config": config,
            }
        )
        if isinstance(contents, str):
            return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.1, 0.2, 0.3])])
        return SimpleNamespace(
            embeddings=[
                SimpleNamespace(values=[0.1, 0.2]),
                SimpleNamespace(values=[0.3, 0.4]),
            ]
        )

    monkeypatch.setattr(llm_mod.embedding_client.models, "embed_content", fake_embed_content)

    single_vec = await llm_mod.aembedding("sinh viên CNTT", "RETRIEVAL_QUERY")
    batch_vecs = await llm_mod.aembedding(["doc 1", "doc 2"], "RETRIEVAL_DOCUMENT")

    assert single_vec == [0.1, 0.2, 0.3]
    assert batch_vecs == [[0.1, 0.2], [0.3, 0.4]]
    assert len(recorded_calls) == 2

    first_call, second_call = recorded_calls
    assert first_call["thread_id"] != loop_thread_id
    assert first_call["model"] == llm_mod.model_name
    assert first_call["contents"] == "sinh viên CNTT"
    assert first_call["config"].output_dimensionality == 1536
    assert first_call["config"].task_type == "RETRIEVAL_QUERY"

    assert second_call["thread_id"] != loop_thread_id
    assert second_call["model"] == llm_mod.model_name
    assert second_call["contents"] == ["doc 1", "doc 2"]
    assert second_call["config"].output_dimensionality == 1536
    assert second_call["config"].task_type == "RETRIEVAL_DOCUMENT"


async def test_aembedding_does_not_block_event_loop_and_runs_concurrently(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    lock = threading.Lock()
    spans: list[tuple[float, float]] = []

    def slow_embed_content(*, model: str, contents: Any, config: Any) -> Any:
        start = time.perf_counter()
        time.sleep(0.15)
        end = time.perf_counter()
        with lock:
            spans.append((start, end))
        return SimpleNamespace(embeddings=[SimpleNamespace(values=[0.5, 0.5])])

    monkeypatch.setattr(llm_mod.embedding_client.models, "embed_content", slow_embed_content)

    async def heartbeat() -> list[float]:
        ticks: list[float] = []
        for _ in range(5):
            await asyncio.sleep(0.02)
            ticks.append(time.perf_counter())
        return ticks

    overall_start = time.perf_counter()
    res1, res2, ticks = await asyncio.gather(
        llm_mod.aembedding("q1", "RETRIEVAL_QUERY"),
        llm_mod.aembedding("q2", "RETRIEVAL_QUERY"),
        heartbeat(),
    )
    overall_elapsed = time.perf_counter() - overall_start

    assert res1 == [0.5, 0.5]
    assert res2 == [0.5, 0.5]
    assert len(spans) == 2
    assert len(ticks) == 5

    earliest_end = min(end for _start, end in spans)
    latest_start = max(start for start, _end in spans)
    ticks_before_embed_finished = [t for t in ticks if t < earliest_end]

    assert len(ticks_before_embed_finished) >= 2
    assert latest_start < earliest_end
    assert overall_elapsed < 0.28
