"""A stdio MCP server for tests."""
import asyncio
import json
import os

from mcp.server.fastmcp import FastMCP

app = FastMCP("fixture")


@app.tool()
async def nap(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "woke"


@app.tool()
def env() -> str:
    return json.dumps(dict(os.environ))


if __name__ == "__main__":
    app.run()
