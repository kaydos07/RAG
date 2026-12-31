from enum import StrEnum


class MemoryCategory(StrEnum):
    IDENTITY = "identity"
    EDUCATION_CREDENTIALS = "education_credentials"
    SKILL_KNOWLEDGE = "skill_knowledge"
    PROJECT_EXPERIENCE = "project_experience"
    GOALS_PLAN_SCHEDULE = "goals_plan_schedule"
    PERSONAL_LIFE_PREFERENCE_NETWORK = "personal_life_preference_network"
    ASSETS_ENVIRONMENT_FINANCE = "assets_environment_finance"


MEMORY_CATEGORY_DESCRIPTIONS: dict[MemoryCategory, str] = {
    MemoryCategory.IDENTITY: (
        "legal details, contact information, digital footprint, medical/emergency information"
    ),
    MemoryCategory.EDUCATION_CREDENTIALS: (
        "school and university background, degrees, certificates"
    ),
    MemoryCategory.SKILL_KNOWLEDGE: "tech stack, hard skills, soft skills",
    MemoryCategory.PROJECT_EXPERIENCE: "clubs, projects, contests, work/activity experience",
    MemoryCategory.GOALS_PLAN_SCHEDULE: "deadlines, goals, timetables, recurring schedules",
    MemoryCategory.PERSONAL_LIFE_PREFERENCE_NETWORK: (
        "habits, daily routine/biological clock, personal style, family and relationships"
    ),
    MemoryCategory.ASSETS_ENVIRONMENT_FINANCE: (
        "digital plans and subscriptions, device/environment settings, personal finance"
    ),
}


def format_memory_categories_for_prompt() -> str:
    """Format all memory categories and descriptions for reuse in LLM prompts."""
    return "\n".join(
        f"- {category.value}: {MEMORY_CATEGORY_DESCRIPTIONS[category]}"
        for category in MemoryCategory
    )
