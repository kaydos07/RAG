import sys
from contextlib import AsyncExitStack
from mcp import ClientSession, StdioServerParameters
from mcp.client.stdio import stdio_client


class MCPManager:
    def __init__(self):
        self.exit_stack = AsyncExitStack()
        self.session: dict[str, ClientSession] = {}
        self.mcp_tools: list[dict] = []       # Schema đã chuyển sang chuẩn Gemini
        self.mcp_prompt: list[dict] = []       
        self.tool_names: set[str] = set()     # Lưu tên để phân luồng nhanh
        self.prompt_name: set[str] = set()    

    async def connect(self):
        server_params = StdioServerParameters(
            command=sys.executable,  # Trỏ đúng python.exe của venv hiện tại
            args=["-m", "app.MCPServer.calendar_mcp_server", "app.MCPServer.gmail_mcp_server"],
        )

        # Mở và giữ sống kết nối stdio + session qua AsyncExitStack
        read, write = await self.exit_stack.enter_async_context(
            stdio_client(server_params)
        )
        self.session = await self.exit_stack.enter_async_context(
            ClientSession(read, write)
        )
        await self.session.initialize()

        # Hỏi server danh sách tool, prompt và chuyển sang format của Gemini Interactions API
        response_tool = await self.session.list_tools()
        response_prompts = await self.session.list_prompts()
        
        self.mcp_tools = []
        self.tool_names = set()

        for tool in response_tool.tools:
            self.tool_names.add(tool.name)
            self.mcp_tools.append({
                "type": "function",
                "name": tool.name,
                "description": tool.description or "",
                "parameters": tool.input_schema,
            })
        try:
            for prompt in response_prompts.prompts:
                self.prompt_name.add(prompt.name)
                self.mcp_prompts.append({
                    "type": "prompt",
                    "name": prompt.name,
                    "description": prompt.description or "",
                    "parameters": prompt.input_schema,
                    "arguments": [
                            {
                                "name": arg.name,
                                "description": arg.description or "",
                                "required": arg.required,
                            }
                            for arg in (prompt.arguments or [])
                    ]
                })
        except Exception as e:
            print(f"[MCP] This server has no prompts or failed to list prompts: {e}")

    async def execute_tool(self, name: str, arguments: dict) -> str:
        if not self.session:
            return '{"success": false, "error": "MCP session is not connected"}'

        result = await self.session.call_tool(name, arguments=arguments)
        # Gom nội dung text trả về từ MCP Server
        texts = [
            block.text for block in result.content
            if getattr(block, "type", None) == "text"
        ]
        return "\n".join(texts)
    
    async def get_prompt(self, name: str) -> str:
        session = self.prompt_to_session.get(name)
        if not session:
            raise ValueError(f"MCP prompt '{name}' not found")

        # Chuẩn MCP yêu cầu giá trị trong arguments là string
        res = await session.get_prompt(name)

        parts = []
        for msg in res.messages:
            if getattr(msg.content, "type", None) == "text":
                parts.append(msg.content.text)
        return "\n".join(parts)

    async def disconnect(self):
        await self.exit_stack.aclose()




# Tạo 1 instance dùng chung trong toàn bộ ứng dụng FastAPI
mcp_manager = MCPManager()