"""Start the FastAPI app via Uvicorn with SelectorEventLoop on Windows.

Note: Do NOT enable reload=True directly on Windows when using async psycopg,
because Uvicorn's reloader spawns a child process that can revert to Windows'
default ProactorEventLoop, which is incompatible with psycopg async I/O.
"""

import asyncio
import sys

import uvicorn


def main() -> None:
    config = uvicorn.Config("app.main:client", host="127.0.0.1", port=8000, log_level="info")
    server = uvicorn.Server(config)

    if sys.platform == "win32": 
        asyncio.run(server.serve(), loop_factory=asyncio.SelectorEventLoop)
    else:
        asyncio.run(server.serve())


if __name__ == "__main__":
    main()
