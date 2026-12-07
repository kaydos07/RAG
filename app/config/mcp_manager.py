import sys
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPManager:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.tool_to_session: dict[str, ClientSession] = {}
        self.tool_to_server: dict[str, str] = {}
        self.prompt_to_session: dict[str, ClientSession] = {}
        self.prompt_to_server: dict[str, str] = {}

        self.mcp_tools: list[dict] = []
        self.mcp_prompts: list[dict] = []
        self.tool_names: set[str] = set()
        self.prompt_names: set[str] = set()
        self.prompt_cache: dict[str, str] = {}

        self.server_configs: dict[str, StdioServerParameters] = {
            "calendar": StdioServerParameters(
                command=sys.executable,
                args=["-m", "app.MCPServer.calendar_mcp_server"],
            ),
            "gmail": StdioServerParameters(
                command=sys.executable,
                args=["-m", "app.MCPServer.gmail_mcp_server"],
            ),
        }

    async def connect(self):
        for server_name, params in self.server_configs.items():
            try:
                await self._connect_one(server_name, params)
                print(f"[MCP] Connected: {server_name}")
            except Exception as e:
                print(f"[MCP] Failed to connect '{server_name}': {e}")

    async def _connect_one(self, server_name: str, server_params: StdioServerParameters):
        read, write = await self.exit_stack.enter_async_context(stdio_client(server_params))
        session = await self.exit_stack.enter_async_context(ClientSession(read, write))
        await session.initialize()

        self.sessions[server_name] = session

        # 1. Nạp danh sách Tools
        response_tools = await session.list_tools()
        for tool in response_tools.tools:
            if tool.name in self.tool_to_session:
                raise ValueError(f"Duplicate MCP tool name: {tool.name}")

            self.tool_to_session[tool.name] = session
            self.tool_to_server[tool.name] = server_name
            self.tool_names.add(tool.name)
            self.mcp_tools.append({
                "type": "function",
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            })

        # 2. Nạp danh sách Prompts (bọc cả lệnh list_prompts trong try)
        try:
            response_prompts = await session.list_prompts()
            for prompt in response_prompts.prompts:
                if prompt.name in self.prompt_to_session:
                    raise ValueError(f"Duplicate MCP prompt name: {prompt.name}")

                self.prompt_to_session[prompt.name] = session
                self.prompt_to_server[prompt.name] = server_name
                self.prompt_names.add(prompt.name)
                self.mcp_prompts.append({
                    "name": prompt.name,
                    "description": prompt.description or "",
                    "arguments": [
                        {
                            "name": arg.name,
                            "description": arg.description or "",
                            "required": arg.required,
                        }
                        for arg in (prompt.arguments or [])
                    ],
                })
        except Exception as e:
            print(f"[MCP] Server '{server_name}' has no prompts or failed to list prompts: {e}")

    async def execute_tool(self, name: str, arguments: dict) -> str:
        session = self.tool_to_session.get(name)
        if not session:
            return f'{{"success": false, "error": "Tool \'{name}\' is not connected"}}'

        result = await session.call_tool(name, arguments=arguments)
        texts = [
            block.text for block in result.content
            if getattr(block, "type", None) == "text"
        ]
        return "\n".join(texts)

    async def get_prompt(self, name: str, arguments: dict[str, str] | None = None) -> str:
        session = self.prompt_to_session.get(name)
        if not session:
            raise ValueError(f"MCP prompt '{name}' not found")

        str_args = {k: str(v) for k, v in arguments.items()} if arguments else None
        res = await session.get_prompt(name, arguments=str_args)

        parts = [
            msg.content.text for msg in res.messages
            if getattr(msg.content, "type", None) == "text"
        ]
        return "\n".join(parts)

    async def get_cached_prompt(self, name: str) -> str:
        if name not in self.prompt_cache:
            self.prompt_cache[name] = await self.get_prompt(name)
        return self.prompt_cache[name]

    async def disconnect(self):
        await self.exit_stack.aclose()
        self.sessions.clear()
        self.tool_to_session.clear()
        self.tool_to_server.clear()
        self.prompt_to_session.clear()
        self.mcp_tools.clear()
        self.mcp_prompts.clear()
        self.tool_names.clear()
        self.prompt_names.clear()
        self.prompt_cache.clear()
        
mcp_manager = MCPManager()