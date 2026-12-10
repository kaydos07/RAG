import sys
from contextlib import AsyncExitStack
from mcp.client.stdio import stdio_client
from langchain.mcp import MCPAdapter
from langchain.tools import BaseTool


class MCPManager:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.adapters: dict[str, MCPAdapter] = {}
        self.tool_to_server: dict[str, str] = {}
        self.lc_tools: list[BaseTool] = []
        self.prompt_cache: dict[str, str] = {}

        # Cấu hình riêng từng server để giữ nguyên tên tool gốc (không bị tự thêm prefix)
        self.server_configs = {
            "calendar": {
                "mcpServers": {
                    "calendar": {
                        "command": sys.executable,
                        "args": ["-m", "app.MCPServer.calendar_mcp_server"],
                    }
                }
            },
            "gmail": {
                "mcpServers": {
                    "gmail": {
                        "command": sys.executable,
                        "args": ["-m", "app.MCPServer.gmail_mcp_server"],
                    }
                }
            },
        }

    async def connect(self):
        for server_name, params in self.server_configs.items():
            try:
                await self._connect_one(server_name, params)
                print(f"[MCP] Connected: {server_name}")
            except Exception as e:
                print(f"[MCP] Failed to connect '{server_name}': {e}")

    async def _connect_one(self, server_name: str, config: dict):
        adapter = await self.exit_stack.enter_async_context(MCPAdapter(config))

        self.adapters[server_name] = adapter

        # 1. Nạp danh sách Tools qua langchain-mcp-adapters
        tools = await adapter.list_tools()
        for tool in tools:
            self.tool_to_server[tool.name] = server_name
        self.lc_tools.extend(tools)

        # 2. Nạp danh sách Prompts và preload prompt không có tham số bắt buộc
        try:
            prompts = await adapter.client.list_prompts()
            for p in prompts:
                has_req = any(arg.required for arg in (p.arguments or []))
                if not has_req:
                    res = await adapter.client.get_prompt(p.name)
                    text = "\n".join(
                        m.content.text
                        for m in res.messages
                        if getattr(m.content, "type", None) == "text"
                    )
                    self.prompt_cache[p.name] = text
        except Exception as e:
            print(f"[MCP] Server '{server_name}' prompts skipped: {e}")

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
        self.adapters.clear()
        self.tool_to_server.clear()
        self.lc_tools.clear()
        self.prompt_cache.clear()
        
mcp_manager = MCPManager()