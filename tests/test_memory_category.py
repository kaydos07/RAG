import pytest
from pydantic import ValidationError

import app.prompts.system as system_prompts
import app.tool.user as user_tools
from app.schemas.memory import MEMORY_CATEGORY_DESCRIPTIONS, MemoryCategory
from app.tool.tool_map import MEMORY_TOOLS


def test_memory_category_descriptions_match_enum_one_to_one() -> None:
    assert len(MemoryCategory) == 7
    assert set(MEMORY_CATEGORY_DESCRIPTIONS.keys()) == set(MemoryCategory)
    for category in MemoryCategory:
        assert category.value == category.value.lower()
        description = MEMORY_CATEGORY_DESCRIPTIONS[category]
        assert isinstance(description, str) and description.strip()


def test_modules_import_single_source_of_truth() -> None:
    assert user_tools.MemoryCategory is MemoryCategory
    assert system_prompts.MemoryCategory is MemoryCategory
    assert not hasattr(user_tools, "memory_category")


def test_prompts_contain_all_categories_and_no_casing_mismatch() -> None:
    for prompt in (
        system_prompts.get_system_instruction(),
        system_prompts.get_background_memory_task_instruction(),
    ):
        assert "assets_environment_Finance" not in prompt
        assert "my laptop setting" not in prompt
        for category in MemoryCategory:
            assert category.value in prompt
            assert MEMORY_CATEGORY_DESCRIPTIONS[category] in prompt


def test_memory_tools_args_schema_validate_category() -> None:
    checked_tools: set[str] = set()

    for tool in MEMORY_TOOLS:
        schema = tool.args_schema
        assert schema is not None
        if "category" not in schema.model_fields:
            continue

        checked_tools.add(tool.name)
        base_payload = (
            {"information": "Người dùng thích đọc sách vào buổi tối."}
            if tool.name == "save_user_information"
            else {}
        )

        for category in MemoryCategory:
            parsed_str = schema.model_validate({**base_payload, "category": category.value})
            assert parsed_str.category == category
            parsed_enum = schema.model_validate({**base_payload, "category": category})
            assert parsed_enum.category == category

        for invalid_value in ("assets_environment_Finance", "invalid_category"):
            with pytest.raises(ValidationError):
                schema.model_validate({**base_payload, "category": invalid_value})

    assert checked_tools == {
        "save_user_information",
        "get_user_information",
        "get_all_user_information",
    }
