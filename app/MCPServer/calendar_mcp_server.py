import sys
from typing import Annotated

from googleapiclient.errors import HttpError
from mcp.server.mcpserver import MCPServer
from pydantic import Field

from app.services.google_auth_service import run_google_api_call

mcp = MCPServer("calendar MCP server")   #V3


def _formater(calendar: dict):
    response = {
        "Success": True,
        "id": calendar.get("id"),
        "description": calendar.get("summary"),
        "startTime": calendar.get("start"),
        "endTime": calendar.get("end"),
        "location": calendar.get("location"),
    }
    return response


@mcp.tool()
async def get_event(
    timeMin: Annotated[str, Field(description="minimum end time to query an event in RFC3339 timestamp format, default value today if user does not request time")],
    calendarId: Annotated[str, Field(description="Target calendar ID, defaults to 'primary'")] = "primary",
    timeMax: Annotated[str, Field(description="Maximum end time to query an event in RFC3339 timestamp format")] = None,
    maxResults: Annotated[int, Field(description="Maximum result")] = 5,
):
    """get upcoming user's event list
        Args:
            time_min: Start of the time range in RFC3339 timestamp format with timezone (e.g., '2011-06-03T10:00:00-07:00').
            time_max: Optional end of the time range in RFC3339 timestamp format with timezone (e.g., '2011-06-03T10:00:00-07:00').
            max_results: Maximum number of events to return (default 10).
    """
    param = {
        "timeMax": timeMax,
        "timeMin": timeMin,
        "calendarId": calendarId,
        "maxResults": maxResults,
        "singleEvents": True,
    }
    try:
        res = await run_google_api_call(
            "calendar",
            "v3",
            lambda service: service.events().list(**param).execute(),
        )
        items = res.get("items", [])
        if not items:
            return "There is no event on this specification date"
        return [_formater(s) for s in items]
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in list_events: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in list_events: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}


@mcp.tool()
async def insert_event(
    summary: Annotated[str, Field(description="Short title of the event")],
    description: Annotated[str, Field(description="Optional detailed note for the event.")],
    startTime: Annotated[str, Field(description="Start date/time in RFC3339 timestamp format with timezone (e.g., '2026-11-25T14:00:00+07:00').")] | None,
    endTime: Annotated[str, Field(description="End date/time in RFC3339 timestamp format with timezone (e.g., '2026-11-25T14:00:00+07:00'). Default value should be startTime but an hours later.")] | None,
    location: Annotated[str, Field(description="Place that occured the event")] | None,
):
    """Create a new event on the user's primary Google Calendar.

    Args:
        summary: Short title of the event.
        location: Place that occured the event.
        start: Start date/time in ISO 8601 format with timezone (e.g., '2026-11-25T14:00:00+07:00').
        end_iso: End date/time in ISO 8601 format with timezone (e.g., '2026-11-25T15:00:00+07:00').
        description: Optional detailed note for the event.
    """
    param = {
        "calendarId": "primary",
        "body": {
            "summary": summary,
            "description": description,
            "location": location,
            "start": {
                "dateTime": startTime,
                "timeZone": "Asia/Ho_Chi_Minh",
            },
            "end": {
                "dateTime": endTime,
                "timeZone": "Asia/Ho_Chi_Minh",
            },
        },
    }
    try:
        res = await run_google_api_call(
            "calendar",
            "v3",
            lambda service: service.events().insert(**param).execute(),
        )
        return {
            "success": True,
            "message": "successfully add an event",
            "id": res.get("id", ""),
        }
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in create_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in create_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}


@mcp.tool()
async def update_event(
    eventId: Annotated[str, Field(description="Target Event Id")],
    summary: Annotated[str, Field(description="Short title of the event")] = None,
    description: Annotated[str, Field(description="Optional detailed note for the event.")] = None,
    location: Annotated[str, Field(description="Place that occured the event")] = None,
    startTime: Annotated[str, Field(description="Start date/time in RFC3339 timestamp format with timezone (e.g., '2026-11-25T14:00:00+07:00').")] = None,
    endTime: Annotated[str, Field(description="End date/time in RFC3339 timestamp format with timezone (e.g., '2026-11-25T14:00:00+07:00').")] = None,
):
    """Update an exist event on the user's primary Google Calendar.

    Args:
        eventId: Target Event Id
        summary: Short title of the event.
        location: Place that occured the event.
        start: Start date/time in ISO 8601 format with timezone (e.g., '2026-11-25T14:00:00+07:00').
        end_iso: End date/time in ISO 8601 format with timezone (e.g., '2026-11-25T15:00:00+07:00').
        description: Optional detailed note for the event.
    """
    body = {}
    if summary is not None:
        body["summary"] = summary
    if description is not None:
        body["description"] = description
    if location is not None:
        body["location"] = location
    if startTime is not None:
        body["start"] = {
            "dateTime": startTime,
            "timeZone": "Asia/Ho_Chi_Minh",
        }
    if endTime is not None:
        body["end"] = {
            "dateTime": endTime,
            "timeZone": "Asia/Ho_Chi_Minh",
        }

    param = {
        "calendarId": "primary",
        "eventId": eventId,
        "body": body,
    }
    try:
        res = await run_google_api_call(
            "calendar",
            "v3",
            lambda service: service.events().patch(**param).execute(),
        )
        return _formater(res)
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in update_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in update_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}


@mcp.tool()
async def get_calendar(maxResults: Annotated[int, Field(description="Maximum calendar result")] = 5):
    """
        Get User's all calendar list.
        Use this to get Calendar id for question demand global event and holiday.
        for example: noel, Viet nam national day holiday
    """
    param = {
        "maxResults": maxResults,
    }
    try:
        function = await run_google_api_call(
            "calendar",
            "v3",
            lambda service: service.calendarList().list(**param).execute(),
        )
        response = [
            {
                "Description": s.get("description"),
                "CalendarId": s.get("id"),
                "Summary": s.get("summary"),
            }
            for s in (function.get("items") or [])
        ]
        return response
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in get_calendar: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in get_calendar: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}


@mcp.tool()
async def delete_event(
    eventId: Annotated[str, Field(description="Target Event Id")],
    calendarId: Annotated[str, Field(description="Target calendar ID, defaults to 'primary'")] = "primary",
):
    """delete an exist event on the user Google Calendar.

    Args:
        eventId: Target Event Id
        calendarId: calendarId, keep it primary as default
    """
    param = {
        "calendarId": calendarId,
        "eventId": eventId,
    }
    try:
        await run_google_api_call(
            "calendar",
            "v3",
            lambda service: service.events().delete(**param).execute(),
        )
        return {"success": True, "message": "successfully delete event"}
    except HttpError as e:
        print(f"[calendar_mcp] HttpError in delete_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}
    except Exception as e:
        print(f"[calendar_mcp] Error in delete_event: {e}", file=sys.stderr)
        return {"success": False, "error": str(e)}


if __name__ == "__main__":
    mcp.run(transport="stdio")
