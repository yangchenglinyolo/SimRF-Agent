"""Expose the RF capability registry over the official MCP SDK's stdio transport."""
import asyncio
import json
from functools import partial

from mcp import stdio_server, types
from mcp.server import Server

from .capabilities import tool_response, tool_specs
from .tool_policy import host_policy


async def list_tools(_context, _params, *, policy):
    return types.ListToolsResult(tools=[types.Tool(**spec) for spec in tool_specs(policy)])


async def call_tool(_context, params, *, policy):
    response = await asyncio.to_thread(tool_response, params.name, params.arguments or {}, policy=policy)
    # Preserve the successful result shape for existing MCP clients.
    failed = not response["ok"]
    result = {"error": response["error"]} if failed else response["result"]
    body = json.dumps(result, ensure_ascii=False, allow_nan=False)
    return types.CallToolResult(structuredContent=result, isError=failed,
                                content=[types.TextContent(type="text", text=body)])


async def serve():
    policy = host_policy()
    server = Server("rf-designbench", version="1.0", on_list_tools=partial(list_tools, policy=policy),
                    on_call_tool=partial(call_tool, policy=policy))
    async with stdio_server() as (reader, writer):
        await server.run(reader, writer, server.create_initialization_options())


def main():
    asyncio.run(serve())
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
