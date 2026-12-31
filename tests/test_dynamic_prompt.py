from typing import Any
from zoneinfo import ZoneInfoNotFoundError

import pytest
from langchain_core.messages import AIMessage, HumanMessage, SystemMessage

import app.graph.nodes as nodes
import app.prompts.system as system_prompts
import app.services.agent as agent_service
from app.MCPServer.gmail_mcp_server import email_guidance


def test_get_system_instruction_full_profile() -> None:
    profile = {
        "user_id": "u-1",
        "full_name": "Alex Doe",
        "birth_year": 2001,
        "occupation_or_school": "Backend Engineer",
        "timezone": "Asia/Ho_Chi_Minh",
        "communication_style": "Trả lời ngắn gọn, súc tích, gạch đầu dòng rõ ràng.",
        "extra_info": {"preferred_language": "vi", "pet": "cat"},
    }

    prompt = system_prompts.get_system_instruction(profile)

    assert "Alex Doe" in prompt
    assert "2001" in prompt
    assert "Backend Engineer" in prompt
    assert "Asia/Ho_Chi_Minh" in prompt
    assert "Trả lời ngắn gọn, súc tích, gạch đầu dòng rõ ràng." in prompt
    assert "Communication Style Priority" in prompt
    assert "preferred_language" in prompt
    assert "None" not in prompt
    assert "{}" not in prompt


def test_get_system_instruction_partial_profile() -> None:
    prompt = system_prompts.get_system_instruction(
        {"full_name": "Taylor", "occupation_or_school": "", "extra_info": {}}
    )

    assert "Taylor" in prompt
    assert "Asia/Ho_Chi_Minh" in prompt
    assert "UTC+07:00" in prompt
    assert "Communication Style Priority" not in prompt
    assert "None" not in prompt
    assert "{}" not in prompt


@pytest.mark.parametrize("profile", [{}, None])
def test_get_system_instruction_empty_or_none_profile(profile: dict[str, Any] | None) -> None:
    prompt = system_prompts.get_system_instruction(profile)

    assert "Asia/Ho_Chi_Minh" in prompt
    assert "UTC+07:00" in prompt
    assert "# User Profile" not in prompt
    assert "None" not in prompt
    assert "{}" not in prompt


def test_get_system_instruction_invalid_timezone_and_missing_tzdata(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    prompt_invalid = system_prompts.get_system_instruction({"timezone": "Invalid/Zone"})
    assert "Asia/Ho_Chi_Minh" in prompt_invalid
    assert "UTC+07:00" in prompt_invalid

    def _raise_not_found(name: str) -> Any:
        raise ZoneInfoNotFoundError(name)

    monkeypatch.setattr(system_prompts, "ZoneInfo", _raise_not_found)
    prompt_no_tzdata = system_prompts.get_system_instruction({"timezone": "Asia/Ho_Chi_Minh"})
    assert "Asia/Ho_Chi_Minh" in prompt_no_tzdata
    assert "UTC+07:00" in prompt_no_tzdata


def test_module_level_prompt_globals_removed_and_memory_prompt_callable() -> None:
    assert not hasattr(system_prompts, "system_instruction")
    assert not hasattr(system_prompts, "background_memory_task_instruction")
    memory_prompt = system_prompts.get_background_memory_task_instruction()
    assert "Asia/Ho_Chi_Minh" in memory_prompt


async def test_load_profile_always_reloads_latest_profile(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(nodes.settings, "DEFAULT_USER_ID", "env-default")
    requested_user_ids: list[str] = []

    async def fake_get_user_profile(user_id: str | None = None) -> dict[str, Any]:
        requested_user_ids.append(user_id or "")
        return {
            "user_id": user_id,
            "timezone": "Asia/Ho_Chi_Minh",
            "communication_style": "Phong cách mới từ DB",
            "extra_info": {},
        }

    monkeypatch.setattr(nodes, "get_user_profile", fake_get_user_profile)

    state: dict[str, Any] = {
        "messages": [],
        "user_id": "",
        "user_profile": {
            "user_id": "env-default",
            "communication_style": "Snapshot cũ",
            "timezone": "Asia/Ho_Chi_Minh",
        },
        "intent": "chat",
        "step_count": 5,
    }

    updates = await nodes.load_profile(state)  # type: ignore[arg-type]

    assert requested_user_ids == ["env-default"]
    assert updates["step_count"] == 0
    assert updates["user_id"] == "env-default"
    assert updates["user_profile"]["communication_style"] == "Phong cách mới từ DB"


async def test_agent_llm_injects_communication_style_from_state() -> None:
    captured_messages: list[Any] = []

    class _FakeLLM:
        async def ainvoke(self, messages: list[Any]) -> AIMessage:
            captured_messages.extend(messages)
            return AIMessage(content="ok")

    node = nodes.make_agent_llm_node(_FakeLLM())
    state: dict[str, Any] = {
        "messages": [HumanMessage(content="Chào bạn")],
        "user_id": "u-1",
        "user_profile": {
            "user_id": "u-1",
            "timezone": "Asia/Ho_Chi_Minh",
            "communication_style": "Giọng điệu hài hước, ngắn gọn",
        },
        "intent": "chat",
        "step_count": 0,
    }

    result = await node(state)  # type: ignore[arg-type]

    assert result["step_count"] == 1
    assert isinstance(captured_messages[0], SystemMessage)
    assert "Giọng điệu hài hước, ngắn gọn" in str(captured_messages[0].content)


def test_email_guidance_cleaned() -> None:
    guidance = email_guidance()
    assert "undergraduate university student" not in guidance
    assert "mìnB1-" not in guidance
    assert "mình - bạn" in guidance


def test_prepare_chat_stream_uses_default_user_id_from_settings(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    monkeypatch.setattr(agent_service, "main_graph", object())
    monkeypatch.setattr(agent_service.settings, "DEFAULT_USER_ID", "custom-default-id")

    _, graph_input, _, _ = agent_service.prepare_chat_stream("hello")

    assert graph_input["user_id"] == "custom-default-id"
