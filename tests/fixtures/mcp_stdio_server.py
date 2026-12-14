"""A stdio MCP server for tests."""
import asyncio
import json
import os

from mcp.server.fastmcp import FastMCP
from pydantic import BaseModel

app = FastMCP("fixture")


class Point(BaseModel):
    x: int
    y: int


@app.tool()
async def nap(seconds: float) -> str:
    await asyncio.sleep(seconds)
    return "woke"


@app.tool()
def env() -> str:
    return json.dumps(dict(os.environ))


@app.tool()
def segment(length: int) -> dict[str, Point]:
    return {"start": Point(x=0, y=0), "end": Point(x=length, y=length)}


if __name__ == "__main__":
    app.run()
