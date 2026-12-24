"""Chat messages without a framework, for the interceptor and the sweep.

The sweep's policy and the scripted models read messages by attribute (``type``,
``content``, ``tool_calls``, ``tool_call_id``), which LangChain messages and
:class:`Message` both have. So one policy serves every front end: LangChain chat models
get LangChain messages (:func:`to_langchain` at the boundary), and the OpenAI SDK gets
its own response objects, built from a :class:`Message` with no LangChain installed.
"""

from __future__ import annotations

import dataclasses
import json
import uuid
from collections.abc import Mapping
from dataclasses import dataclass, field
from typing import TYPE_CHECKING, Any

from agentprobe._text import message_text

if TYPE_CHECKING:
    from agentprobe.scripted_model import Served


@dataclass
class Message:
    """One chat message. ``type`` is LangChain's: ``"human"``, ``"ai"``, ``"system"`` or
    ``"tool"``."""

    type: str
    content: Any = ""
    #: ``{"name", "args", "id", "type": "tool_call"}`` per call, as LangChain has them.
    tool_calls: list[dict[str, Any]] = field(default_factory=list)
    #: Calls whose arguments aren't a JSON object (``"args"`` is the raw string).
    invalid_tool_calls: list[dict[str, Any]] = field(default_factory=list)
    tool_call_id: str | None = None
    name: str | None = None
    additional_kwargs: dict[str, Any] = field(default_factory=dict)
    response_metadata: dict[str, Any] = field(default_factory=dict)

    def model_copy(self, *, update: Mapping[str, Any] | None = None) -> Message:
        """A copy with *update* applied (the name LangChain's messages use)."""
        return dataclasses.replace(self, **dict(update or {}))


_CHUNK_TYPES = {
    "AIMessageChunk": "ai",
    "HumanMessageChunk": "human",
    "SystemMessageChunk": "system",
    "ToolMessageChunk": "tool",
}


def kind(m: Any) -> str:
    """The message's type, with LangChain's chunk types folded into their message type."""
    t = str(getattr(m, "type", ""))
    return _CHUNK_TYPES.get(t, t)


def ai(
    content: Any = "",
    calls: list[dict[str, Any]] | None = None,
    *,
    invalid: list[dict[str, Any]] | None = None,
    extra: Mapping[str, Any] | None = None,
    metadata: Mapping[str, Any] | None = None,
) -> Message:
    """A model reply. ``calls`` are ``{"name", "args", "id"}``; the raw OpenAI form goes
    in ``additional_kwargs["tool_calls"]`` as LangChain's providers put it."""
    tool_calls = [
        {
            "name": c["name"],
            "args": c["args"],
            "id": c.get("id") or f"call_{uuid.uuid4().hex[:16]}",
            "type": "tool_call",
        }
        for c in calls or []
    ]
    return Message(
        type="ai",
        content=content,
        tool_calls=tool_calls,
        invalid_tool_calls=list(invalid or []),
        additional_kwargs=dict(extra or {}),
        response_metadata={
            "finish_reason": "tool_calls" if tool_calls or invalid else "stop",
            **dict(metadata or {}),
        },
    )


def to_langchain(m: Any) -> Any:
    """*m* as a LangChain message: a :class:`Message` reply becomes an ``AIMessage``;
    anything else (already a LangChain message) is returned as it is."""
    if not isinstance(m, Message):
        return m
    from langchain_core.messages import AIMessage, HumanMessage, SystemMessage, ToolMessage

    if m.type == "ai":
        return AIMessage(
            content=m.content,
            tool_calls=m.tool_calls,
            invalid_tool_calls=m.invalid_tool_calls,
            additional_kwargs=m.additional_kwargs,
            response_metadata=m.response_metadata,
        )
    if m.type == "tool":
        return ToolMessage(m.content, tool_call_id=m.tool_call_id or "", name=m.name)
    if m.type == "system":
        return SystemMessage(m.content)
    return HumanMessage(m.content)


def _text(content: Any) -> str:
    if content is None:
        return ""
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "".join(
            str(part.get("text", "")) if isinstance(part, dict) else str(getattr(part, "text", ""))
            for part in content
        )
    return str(content)


def from_openai(raw: Any) -> list[Message]:
    """OpenAI chat messages (dicts or SDK objects) as :class:`Message` objects."""
    out: list[Message] = []
    for m in raw or []:
        d = m if isinstance(m, dict) else (m.model_dump() if hasattr(m, "model_dump") else dict(m))
        role = d.get("role")
        text = _text(d.get("content"))
        if role in ("system", "developer"):
            out.append(Message("system", text))
        elif role == "user":
            out.append(Message("human", text))
        elif role == "assistant":
            calls = []
            for tc in d.get("tool_calls") or []:
                fn = tc.get("function") or {}
                try:
                    args = json.loads(fn.get("arguments") or "{}")
                except ValueError:
                    args = {}
                calls.append(
                    {
                        "name": fn.get("name") or "",
                        "args": args if isinstance(args, dict) else {},
                        "id": tc.get("id") or "",
                        "type": "tool_call",
                    }
                )
            out.append(Message("ai", text, tool_calls=calls))
        elif role in ("tool", "function"):
            out.append(
                Message("tool", text, tool_call_id=d.get("tool_call_id") or d.get("name") or "")
            )
    return out


def normalize(m: Any) -> dict[str, Any]:
    """*m* (a LangChain message or a :class:`Message`) as a scripted model records it."""
    from agentprobe.scripted_model import message

    text = message_text(m)
    t = kind(m)
    if t == "tool":
        return message("tool", text, name=getattr(m, "name", None), tool_call_id=m.tool_call_id)
    if t == "ai":
        ids = [c.get("id") or "" for c in getattr(m, "tool_calls", None) or []]
        ids += [c.get("id") or "" for c in getattr(m, "invalid_tool_calls", None) or []]
        return message("assistant", text, tool_call_ids=[i for i in ids if i])
    if t == "system":
        return message("system", text)
    if t == "human":
        return message("user", text)
    return message(t or "unknown", text)


def tool_names(tools: Any) -> list[str]:
    """The names of the tools a request binds (OpenAI or Anthropic tool specs)."""
    names: list[str] = []
    for t in tools or []:
        if isinstance(t, dict):
            fn = t.get("function")
            name = fn.get("name") if isinstance(fn, dict) else t.get("name")
            if isinstance(name, str):
                names.append(name)
    return names


def from_served(served: Served) -> Message:
    """The reply a scripted model serves, as LangChain's provider integrations report it:
    arguments parsed when they are a JSON object, else an invalid tool call with the raw
    string."""
    tool_calls: list[dict[str, Any]] = []
    invalid: list[dict[str, Any]] = []
    raw: list[dict[str, Any]] = []
    for cid, call in served.tool_calls:
        arguments = call.raw_args if call.raw_args is not None else json.dumps(call.args)
        raw.append(
            {"id": cid, "type": "function", "function": {"name": call.name, "arguments": arguments}}
        )
        try:
            parsed = json.loads(arguments)
        except ValueError:
            parsed = None
        if isinstance(parsed, dict):
            tool_calls.append({"name": call.name, "args": parsed, "id": cid})
        else:
            invalid.append(
                {
                    "name": call.name,
                    "args": arguments,
                    "id": cid,
                    "error": "arguments are not a JSON object",
                    "type": "invalid_tool_call",
                }
            )
    return ai(
        served.content,
        tool_calls,
        invalid=invalid,
        extra={"tool_calls": raw} if raw else {},
        metadata={
            "finish_reason": "tool_calls" if raw else "stop",
            "model_name": "agentprobe-scripted",
        },
    )
