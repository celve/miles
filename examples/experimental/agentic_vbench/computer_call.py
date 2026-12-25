"""Run one call of AgenticVBench Pro's desktop MCP tool inside the policy sandbox, through the server's own validation.

    computer_call.py --schema            print the tool's name, description and JSON schema
    computer_call.py <base64 JSON args>  print the text result; an image goes to --out
"""

import argparse
import asyncio
import base64
import json
import sys
from pathlib import Path

sys.path.insert(0, "/opt/avb")

import avb_desktop_mcp as desktop  # noqa: E402


async def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("args", nargs="?")
    parser.add_argument("--schema", action="store_true")
    parser.add_argument("--out", type=Path)
    opts = parser.parse_args()
    (tool,) = await desktop.mcp.list_tools()
    if opts.schema:
        print(json.dumps({"name": tool.name, "description": tool.description, "parameters": tool.inputSchema}))
        return
    try:
        result = await desktop.mcp.call_tool(tool.name, json.loads(base64.b64decode(opts.args)))
    except Exception as exc:  # an MCP client shows the model a rejected call as text
        print(f"[computer error] {exc}")
        return
    for block in result[0] if isinstance(result, tuple) else result:
        if block.type == "text":
            print(block.text)
        else:
            opts.out.write_bytes(base64.b64decode(block.data))


if __name__ == "__main__":
    asyncio.run(main())
