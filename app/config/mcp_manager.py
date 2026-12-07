import sys
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client
from langchain_mcp_adapters.tools import load_mcp_tools
from langchain.tools import BaseTool


class MCPManager:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.sessions: dict[str, ClientSession] = {}
        self.tool_to_server: dict[str, str] = {}
        self.prompt_to_session: dict[str, ClientSession] = {}

        self.lc_tools: list[BaseTool] = []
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

        # 1. Nạp danh sách Tools qua langchain-mcp-adapters
        tools = await load_mcp_tools(session)
        for tool in tools:
            if tool.name in self.tool_to_server:
                raise ValueError(f"Duplicate MCP tool name: {tool.name}")
            self.tool_to_server[tool.name] = server_name
        self.lc_tools.extend(tools)

        # 2. Nạp danh sách Prompts và preload prompt không có tham số bắt buộc
        try:
            prompts_res = await session.list_prompts()
            for p in prompts_res.prompts:
                if p.name in self.prompt_to_session:
                    raise ValueError(f"Duplicate MCP prompt name: {p.name}")
                self.prompt_to_session[p.name] = session
                has_req = any(arg.required for arg in (p.arguments or []))
                if not has_req:
                    res = await session.get_prompt(p.name)
                    text = "\n".join(
                        m.content.text for m in res.messages
                        if getattr(m.content, "type", None) == "text"
                    )
                    self.prompt_cache[p.name] = text
        except Exception as e:
            print(f"[MCP] Server '{server_name}' has no prompts or failed to list prompts: {e}")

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
        self.tool_to_server.clear()
        self.prompt_to_session.clear()
        self.lc_tools.clear()
        self.prompt_cache.clear()
        
mcp_manager = MCPManager()