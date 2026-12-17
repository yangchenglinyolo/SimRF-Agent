"""Expose the RF capability registry over the official MCP SDK's stdio transport."""
import asyncio
import base64
import json
import os
from pathlib import Path
import tempfile
from functools import partial
from typing import Any

from mcp import stdio_server, types
from mcp.server import Server

from .capabilities import tool_response, tool_specs
from .tool_policy import host_policy

_ROOT = Path(__file__).resolve().parents[1]
_MAX_INLINE_IMAGE_BYTES = 2_000_000


def _extract_inline_images(result: Any) -> list[types.ImageContent]:
    """Attach safe ImageContent list when visual_self_check contains contact_sheet_png / roi_zoom_png."""
    if os.environ.get("RF_MCP_DISABLE_INLINE_IMAGES") == "1" or not isinstance(result, dict):
        return []
    vsc = result.get("visual_self_check")
    if not isinstance(vsc, dict) and isinstance(result.get("audit_3d"), dict):
        vsc = result["audit_3d"].get("visual_self_check")
    if not isinstance(vsc, dict):
        return []
    runs_root = (_ROOT / "runs").resolve()
    tmp_root = Path(tempfile.gettempdir()).resolve()
    images: list[types.ImageContent] = []
    seen: set[Path] = set()
    for key in ("contact_sheet_png", "roi_zoom_png"):
        raw_png = vsc.get(key)
        if not isinstance(raw_png, str) or not raw_png.strip():
            continue
        cand = Path(raw_png)
        if cand.suffix.lower() != ".png" or cand.is_symlink() or not cand.is_file():
            continue
        try:
            resolved = cand.resolve(strict=True)
        except OSError:
            continue
        if resolved in seen or not (resolved.is_relative_to(runs_root) or resolved.is_relative_to(tmp_root)):
            continue
        size = resolved.stat().st_size
        if size <= 0 or size > _MAX_INLINE_IMAGE_BYTES:
            continue
        seen.add(resolved)
        encoded = base64.b64encode(resolved.read_bytes()).decode("ascii")
        images.append(types.ImageContent(type="image", data=encoded, mimeType="image/png"))
    return images


async def list_tools(_context, _params, *, policy):
    return types.ListToolsResult(tools=[types.Tool(**spec) for spec in tool_specs(policy)])


async def call_tool(_context, params, *, policy):
    response = await asyncio.to_thread(tool_response, params.name, params.arguments or {}, policy=policy)
    # Preserve the successful result shape for existing MCP clients.
    failed = not response["ok"]
    result = {"error": response["error"]} if failed else response["result"]
    body = json.dumps(result, ensure_ascii=False, allow_nan=False)
    images = [] if failed else _extract_inline_images(result)
    return types.CallToolResult(structuredContent=result, isError=failed,
                                content=[types.TextContent(type="text", text=body), *images])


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
