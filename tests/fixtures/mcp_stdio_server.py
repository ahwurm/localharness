"""A stdio MCP server for tests."""
import asyncio

from mcp.server.fastmcp import FastMCP

app = FastMCP("fixture")


@app.tool()
async def nap(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "woke"


if __name__ == "__main__":
    app.run()
