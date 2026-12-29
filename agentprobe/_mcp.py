"""Failures of MCP tools, as an agent sees them (internal).

``langchain-mcp-adapters`` turns each tool of an MCP server into a LangChain tool. When
such a tool fails, what the app gets depends on how it failed:

- the server reports an error (``isError: true``): the adapter raises a ``ToolException``,
  which from 0.3 its own handler sends to the model as the tool's result by default;
- the request times out or the connection is lost: the MCP client raises ``McpError``,
  which goes past that handler.

The sweep injects the same exceptions. The first one comes from the installed adapter
itself (its public converter, given a session that returns an error result), so it is
whatever that version raises. Nothing here imports the adapter unless the app has.
"""

from __future__ import annotations

import inspect
import sys
from dataclasses import dataclass
from typing import Any

_ADAPTER = "langchain_mcp_adapters.tools"


@dataclass(frozen=True)
class McpFaults:
    """The exception each kind of failure raises from an MCP tool."""

    error: BaseException
    rate_limit: BaseException
    timeout: BaseException
    disconnect: BaseException


def adapter_loaded() -> bool:
    return _ADAPTER in sys.modules


def is_mcp_tool(tool: Any) -> bool:
    """*tool* was made by langchain-mcp-adapters."""
    return adapter_loaded() and (
        getattr(getattr(tool, "coroutine", None), "__module__", None) == _ADAPTER
    )


def mcp_result(value: Any) -> Any:
    """What the installed adapter returns when a server's text is *value*: from 0.2 a list
    with one text block, which an app may read, and before that a string. An empty *value*
    is a server that returned no content. A value that isn't text, or a version that can't
    be asked, leaves it as it is."""
    if not isinstance(value, str):
        return value
    try:
        return _answer(value, error=False)
    except Exception:  # noqa: BLE001 - the caller's own value still runs the scenario
        return value


def mcp_faults(tool: str) -> McpFaults | None:
    """What the installed adapter and MCP client raise for *tool*, or None if this version
    of them can't be asked."""
    try:
        from mcp.shared.exceptions import McpError
        from mcp.types import CONNECTION_CLOSED, ErrorData

        return McpFaults(
            error=_reported(f"Error executing tool {tool}: HTTP 503 (injected by AgentProbe)"),
            rate_limit=_reported(
                f"Error executing tool {tool}: rate limit exceeded, HTTP 429 "
                "(injected by AgentProbe)"
            ),
            timeout=McpError(
                ErrorData(
                    code=408,  # what the client's own read timeout uses
                    message="Timed out while waiting for response to ClientRequest "
                    "(injected by AgentProbe)",
                )
            ),
            disconnect=McpError(
                ErrorData(
                    code=CONNECTION_CLOSED, message="Connection closed (injected by AgentProbe)"
                )
            ),
        )
    except Exception:  # noqa: BLE001 - the caller falls back and says so
        return None


def _reported(message: str) -> BaseException:
    """The exception the adapter raises when a server returns *message* as an error. Any
    other exception is this module failing to ask, and is left to the caller."""
    from langchain_core.tools import ToolException

    try:
        _answer(message, error=True)
    except ToolException as exc:
        return exc.with_traceback(None)
    raise RuntimeError("the adapter returned an error result as a normal one")


def _answer(text: str, *, error: bool) -> Any:
    """What a tool call gives when the server answers *text*: the adapter's own code, with
    a session that needs no server."""
    from langchain_mcp_adapters.tools import convert_mcp_tool_to_langchain_tool
    from mcp.types import CallToolResult, TextContent, Tool

    content: list[Any] = [TextContent(type="text", text=text)] if text else []

    class Session:
        async def call_tool(self, *args: Any, **kwargs: Any) -> Any:
            return CallToolResult(content=content, isError=error)

    session: Any = Session()
    made: Any = convert_mcp_tool_to_langchain_tool(
        session, Tool(name="agentprobe_answer", inputSchema={"type": "object", "properties": {}})
    )
    # Unwrapped: inside a sweep the new tool is stubbed like any other.
    call = inspect.unwrap(made.coroutine)()
    try:
        call.send(None)  # nothing in it waits, so one step runs it to the end
    except StopIteration as done:
        return done.value[0]
    finally:
        call.close()
    raise RuntimeError("the adapter waited on something other than the session")
