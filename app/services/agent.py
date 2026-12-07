import json
from app.config.settings import settings
from app.config.llm import client
from app.schemas.tools import tools, memory_tools
from app.tool.tool_map import TOOL_MAPS
from app.config.mcp_manager import mcp_manager
from app.prompts.system import system_instruction, save_information_instruction


model_name = settings.MODEL_NAME

SERVER_PROMPTS: dict[str, list[str]] = {
    "gmail": ["email_guidance"],
}

#get initial sever instruction
async def get_server_instruction(content: str):
    system_prompt = ""
    if "gmail" in content or "mail" in content:
        system_prompt += await mcp_manager.get_cached_prompt("email_guidance")
    return system_prompt


#resolving a chat request
async def invoke_AI(content: str, max_call: int = 5):
    external_tools = tools + mcp_manager.mcp_tools
    init_server_instruction = await get_server_instruction(content) + system_instruction
    external_system_instruction = system_instruction
    server_list: set[str] = set()
     
    response = client.interactions.create(
        model=model_name,
        input=content,
        tools=external_tools,
        system_instruction=init_server_instruction
    )
    for i in range(max_call):  
        function_call = [
            step for step in response.steps if step.type == "function_call"
        ]
        if(not function_call):
            break
        tool_response = []
        # apply function call to exteranl tool and mcp tool
        for call in function_call:
            args = call.arguments
            if call.name in TOOL_MAPS:
                print(f"funtion tool called: {call.name}")
                function = TOOL_MAPS.get(f"{call.name}") 
                try:
                    result = json.dumps(function(**args), ensure_ascii=False)
                except Exception as e:
                    result = json.dumps({"success": False, "error": str(e)})
            if call.name in mcp_manager.tool_names:
                print(f"mcp tool called: {call.name}")
                try: 
                    server_name = mcp_manager.tool_to_server[call.name]
                    if server_name not in server_list and server_name in SERVER_PROMPTS:
                        for prompt in SERVER_PROMPTS[server_name]:
                            external_system_instruction += await mcp_manager.get_cached_prompt(prompt)
                    server_list.add(server_name)
                    result = await mcp_manager.execute_tool(call.name, args)
                except Exception as e:
                    result = json.dumps({"success": False, "error": str(e)})
            tool_response.append(
                {
                    "type": "function_result",
                    "name": call.name,
                    "call_id": call.id,
                    "result": [
                        {
                            "type": "text", 
                            "text": result
                        }
                    ],
                }
            )
            response = client.interactions.create(
                model=model_name,
                previous_interaction_id=response.id,
                input=tool_response,
                tools=external_tools,
                system_instruction=external_system_instruction
            )    
    return response.output_text
    
#seperate ai function for background task about saving user's information
def save_user_information_ai(content: str):
    response = client.interactions.create(
        model=model_name,
        input=content,
        tools=memory_tools,
        system_instruction=save_information_instruction
    )
    function_call = [
        step for step in response.steps if step.type == "function_call"
    ]
    tool_response = []
    for call in function_call:
        args = call.arguments
        if call.name == "save_user_information":
            print(f"memory tool called: save_user_information")
            function = TOOL_MAPS.get("save_user_information")
            try:
                result = json.dumps(function(**args), ensure_ascii=False)
            except Exception as e:
                result = json.dumps({"success": False, "error": str(e)})