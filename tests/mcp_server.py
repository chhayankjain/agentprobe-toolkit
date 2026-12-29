"""A real MCP server (stdio) for test_sweep_mcp.py. Each tool call is written to a log.

python mcp_server.py LOG MODE    MODE: ok, empty, error, crash or slow
"""

import os
import pathlib
import sys
import time

from mcp.server.fastmcp import FastMCP

log, mode = sys.argv[1:3]
server = FastMCP("orders", log_level="ERROR")


def _ran(tool: str) -> str | None:
    with pathlib.Path(log).open("a") as f:
        f.write(tool + "\n")
    if mode == "error":
        raise RuntimeError("database down")
    if mode == "crash":
        os._exit(1)
    if mode == "slow":
        time.sleep(3)
    return None if mode == "empty" else f"{tool} done"


@server.tool()
def get_order(order_id: str):
    """Look up an order."""
    return _ran("get_order")


@server.tool()
def refund(order_id: str, cents: int):
    """Refund an order."""
    return _ran("refund")


server.run()
