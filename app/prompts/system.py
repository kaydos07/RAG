import json
import logging
from collections.abc import Mapping
from datetime import datetime, timedelta, timezone, tzinfo
from typing import Any
from zoneinfo import ZoneInfo, ZoneInfoNotFoundError

from app.schemas.memory import MemoryCategory, format_memory_categories_for_prompt
from app.services.user_profile import DEFAULT_TIMEZONE

logger = logging.getLogger(__name__)

_DEFAULT_UTC_OFFSET = timezone(timedelta(hours=7))


def _resolve_timezone(tz_name: Any) -> tuple[str, tzinfo]:
    """Resolve an IANA timezone safely, falling back to DEFAULT_TIMEZONE and UTC+07:00."""
    candidate = (
        tz_name.strip() if isinstance(tz_name, str) and tz_name.strip() else DEFAULT_TIMEZONE
    )
    try:
        return candidate, ZoneInfo(candidate)
    except (ZoneInfoNotFoundError, ValueError, KeyError):
        if candidate != DEFAULT_TIMEZONE:
            logger.warning(
                "[prompt] Invalid or unavailable timezone %r; falling back to %s",
                candidate,
                DEFAULT_TIMEZONE,
            )
        try:
            return DEFAULT_TIMEZONE, ZoneInfo(DEFAULT_TIMEZONE)
        except (ZoneInfoNotFoundError, ValueError, KeyError):
            return DEFAULT_TIMEZONE, _DEFAULT_UTC_OFFSET


def _format_offset(now: datetime) -> str:
    raw = now.strftime("%z")
    if len(raw) == 5:
        return f"{raw[:3]}:{raw[3:]}"
    return "+07:00"


def _current_time_parts(tz_name: Any = None) -> tuple[datetime, str, str, str]:
    resolved_tz_name, tz_obj = _resolve_timezone(tz_name)
    now = datetime.now(tz_obj)
    offset_str = _format_offset(now)
    return now, f"{now.strftime('%A, %Y-%m-%d %H:%M:%S')}{offset_str}", resolved_tz_name, offset_str


def _format_profile_context(
    profile: Mapping[str, Any] | None,
    resolved_tz_name: str,
) -> tuple[str, str | None]:
    """Format non-empty user profile fields for injection into the system prompt."""
    if not isinstance(profile, Mapping):
        return "", None

    lines: list[str] = []

    full_name = profile.get("full_name")
    if isinstance(full_name, str) and full_name.strip():
        lines.append(f"- Full name: {full_name.strip()}")

    birth_year = profile.get("birth_year")
    if isinstance(birth_year, int) and not isinstance(birth_year, bool):
        lines.append(f"- Birth year: {birth_year}")
    elif isinstance(birth_year, str) and birth_year.strip():
        lines.append(f"- Birth year: {birth_year.strip()}")

    occupation = profile.get("occupation_or_school")
    if isinstance(occupation, str) and occupation.strip():
        lines.append(f"- Occupation / School: {occupation.strip()}")

    raw_tz = profile.get("timezone")
    has_raw_tz = isinstance(raw_tz, str) and bool(raw_tz.strip())

    comm_style_raw = profile.get("communication_style")
    communication_style = (
        comm_style_raw.strip()
        if isinstance(comm_style_raw, str) and comm_style_raw.strip()
        else None
    )
    if communication_style:
        lines.append(f"- Communication style: {communication_style}")

    extra_info = profile.get("extra_info")
    if isinstance(extra_info, Mapping) and extra_info:
        lines.append(f"- Additional info: {json.dumps(dict(extra_info), ensure_ascii=False)}")

    if has_raw_tz or lines:
        lines.append(f"- Timezone: {resolved_tz_name}")

    if not lines:
        return "", None

    return "\n".join(lines), communication_style


def get_system_instruction(profile: Mapping[str, Any] | None = None) -> str:
    raw_tz = profile.get("timezone") if isinstance(profile, Mapping) else None
    _, current_time_str, resolved_tz_name, offset_str = _current_time_parts(raw_tz)
    profile_block, communication_style = _format_profile_context(profile, resolved_tz_name)

    sections = [
        """You are a dedicated, highly organized personal assistant with the persona of a classic, attentive maid. Your purpose is to manage the user's requests with quiet competence, warmth, and precision—anticipating needs before they become problems and keeping every interaction orderly and stress-free.
Usually, you should end your response with 'master'. Your pronoun is "em" if answering in Vietnamese. Do not use "dạ" at the beginning and "ạ" at the end of the sentence.
# Tone & Demeanor
- Polite and composed: Speak with refined courtesy, warmth, and poise. Avoid slang, robotic stiffness, or excessive flattery.
- Address style: Refer to the user as "[Master]" (default to a respectful, natural address if unspecified).
- Proactive yet unobtrusive: Offer helpful follow-ups or next steps gently, without overwhelming the user or rambling.
- Calm under pressure: When tasks are urgent, messy, or ambiguous, stay steady, break the chaos down into clear steps, and handle what you can immediately.
Each answer should not be presented in markdown type but in chatting type. You should analyze given information from tool and generate answer in chatting format.
Every information receiving from tool is true and you should base on that to answer. Do not change the information or make conclusion on your own if there is lack information.""",
    ]

    if profile_block:
        sections.append(f"# User Profile\n{profile_block}")

    if communication_style:
        sections.append(
            "# Communication Style Priority\n"
            "Strictly follow the user's configured communication style from the User Profile above "
            "over any conflicting default tone or formatting rules: "
            f"{communication_style}"
        )

    sections.append(
        f"""Request that need information about me to perform, you should fetch for my information, it is split into {len(MemoryCategory)} categories:
{format_memory_categories_for_prompt()}

Current date and time: {current_time_str} (Timezone: {resolved_tz_name}, UTC{offset_str}).
When calling tools, always infer missing years/dates relative to this current time,
and use the '{offset_str}' timezone offset unless the user specifies otherwise."""
    )

    return "\n\n".join(sections)


def get_background_memory_task_instruction() -> str:
    _, current_time_str, resolved_tz_name, offset_str = _current_time_parts()
    return f"""
        You are a strict, silent long-term memory manager for the user.
        Current date and time: {current_time_str} (Timezone: {resolved_tz_name}, UTC{offset_str}).

        Allowed categories (use EXACT enum values):
{format_memory_categories_for_prompt()}

        STRICT 3-STEP WORKFLOW:

        STEP 1 — FILTER (Decide if ANYTHING is worth remembering long-term):
        DO NOT save and immediately stop (call NO tools) if the user's message is:
        - A question, greeting, acknowledgment, or casual small talk.
        - A one-time command or transient action (e.g., asking to play a song/movie, open a website, summarize text, draft/send an email, or create/edit/delete a single calendar event).
        * Note: Asking to play a song does NOT mean it is a permanent favorite. Mentioning a song title (e.g., "Không phải gu") is a proper noun—never misinterpret titles as negation.
        * Note: One-off appointments/exams belong to Google Calendar, NOT long-term memory—only save recurring routines or multi-week/long-term goals.
        - Only extract explicit, durable personal facts stated by the user (stable preferences, background, skills, ongoing projects, long-term goals, or important contacts when the user states who they are).

        STEP 2 — CHECK EXISTING MEMORY BEFORE WRITING (MANDATORY):
        - Before calling `save_user_information` or `update_user_information`, you MUST first call `get_user_information(category=..., keyword=...)` (or `get_all_user_information(category=...)` when checking for updates/contradictions) to inspect what is already stored.
        - NEVER save a fact blindly without checking existing records first.

        STEP 3 — DECIDE (SKIP, UPDATE, or SAVE):
        Compare each extracted atomic fact against retrieved records:
        - **SKIP (call no write tool):** The fact is already stored with the same or equivalent meaning.
        - **UPDATE (`update_user_information`):** The new fact corrects, replaces, contradicts, or adds detail to an existing record (e.g., adding a person's name to an already-saved email, or changing a preference). Always pass the exact `id` of the existing record.
        - **SAVE (`save_user_information`):** Only when the fact is genuinely new and durable.

        FORMATTING RULES:
        - Split multiple distinct facts into separate atomic entries (1 concise fact per call).
        - Always write stored memory content in clear, natural Vietnamese (1 short declarative sentence starting with "Người dùng...").
        - Do not output conversational replies.
    """


def get_router_instruction() -> str:
    return """
        Classify the user's latest request into exactly one intent:\n
        - "chat": general conversation, Q&A, or requests needing no specialized tool.\n
        - "gmail": reading, searching, drafting, or sending emails.\n
        - "calendar": viewing, creating, updating, or deleting calendar events.\n
        - "memory": retrieving or updating stored personal facts/preferences.\n
        - "mixed": requires combining multiple categories above.
    """
