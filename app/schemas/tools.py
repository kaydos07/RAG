tools = [
    {
        "type": "function",
        "name": "save_event",
        "description": "Save an upcoming event with its title, detailed description, and scheduled date/time into memory",
        "parameters": {
            "type": "object",
            "properties": {
                "title": {
                    "type": "string",
                    "description": "short and clear about the event. Straight to the main point of the event"
                    },
                "description": {
                    "type": "string",
                    "description": "detailed note about the event." 
                    },
                "date": {
                    "type": "string",
                    "format": "datetime",
                    "description": "Date and time of the event in ISO 8601 format (e.g., '2026-11-25T14:30:00+07:00')"
                    },
            },
            "required": ["title", "description", "date"],
        },
    },
]

memory_tools = [{
    {
        "type": "function",
        "name": "save_user_information",
        "description": "Save new information about user for further task in need.",
        "parameters": {
            "type": "object",
            "properties": {
                "category": {
                    "type": "string",
                    "description": "the category of which this information is on"
                    },
                "information": {
                    "type": "string",
                    "enum": ["identity", "education and credentials", "skill and knowledge", "project and experience", "goals, plan and  schedule", "personal life, preference and nerwork", "assets, environment, and Finance"],
                    "description": "short 1 or 2 sentence about this information. This information should only include 1 unique information about user, it should not contain 2 or more information" 
                    },
            },
            "required": ["category", "information"],
        },
    },
}]