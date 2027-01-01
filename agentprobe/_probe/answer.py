"""Reads the agent's answer out of what it returned."""

from __future__ import annotations

from typing import Any

from agentprobe._stream import StreamedOutput
from agentprobe._text import UNREAD_TEXT, message_text, other_content


def _answer_text(output: Any) -> str | None:
    return _answer_parts(output)[0]


def _answer_parts(output: Any) -> tuple[str | None, Any, str | None]:
    """The answer's text; the value it was made from with str() (None when it came
    from text); and the field it was read from (``"content"`` for a message), so
    ``redact_keys`` still applies to it. One function picks all three, so reports
    show what assertions check."""
    if output is None:
        return None, None, None
    if isinstance(output, str):
        return output, None, None
    if isinstance(output, StreamedOutput):
        # Strict parsing: only text from known shapes. Text read from a message's content
        # keeps that field, so redact_keys=["content"] masks it as it would unstreamed.
        return output.text, None, "content" if output._from_content else None
    if isinstance(output, dict):
        if "output" in output:
            return _answer_parts(output["output"])
        messages = output.get("messages")
        if isinstance(messages, (str, list, tuple)) and not messages:
            return "", None, None  # an explicitly empty message list: no answer text
    message = _last_message(output)
    return (str(output), output, None) if message is _NO_MESSAGE else _message_parts(message)


_NO_MESSAGE: Any = object()


def _last_message(output: Any) -> Any:
    """The message the answer is read from, or ``_NO_MESSAGE``."""
    if not isinstance(output, dict):
        return output if hasattr(output, "content") else _NO_MESSAGE
    if "output" in output:
        return _last_message(output["output"])
    messages = output.get("messages")
    if messages:
        # A list of messages (the last one is the answer), or one message on its
        # own, such as a LangGraph node update. Only that message is read, never
        # the rest of the state around it.
        return messages[-1] if isinstance(messages, (list, tuple)) else messages
    return output if "role" in output and "content" in output else _NO_MESSAGE


def _why_not_empty(output: Any) -> tuple[str, str] | None:
    """Why an answer without text still isn't an empty one: (status, message), or None. A
    stream may have items AgentProbe can't read, and the last message may hold a tool call
    or content such as an image."""
    if isinstance(output, StreamedOutput):
        if output.unparsed and (output._unread_since or not output._answered):
            # Not their names: a dict's has its keys, which redact_keys may hide.
            return (
                "unassessed",
                "the agent streamed items AgentProbe can't read (raw_output.unparsed lists "
                "their types) and no text",
            )
        other = output._other
    else:
        message = _last_message(output)
        if message is None:
            return "unassessed", "the last message is None"
        other = other_content(message)
    if other is None:
        return None
    status = "unassessed" if other == UNREAD_TEXT else "fail"
    return status, f"the last message has no text, but {other}"


def _message_parts(message: Any) -> tuple[str, Any, str | None]:
    """The text of one message: a LangChain message, an OpenAI-style ``{"role",
    "content"}`` dict, a string, or a list of content blocks. Anything else is its
    str(), with the value kept so reports can mask binary data in it."""
    key: str | None = "content"
    if isinstance(message, dict):
        content = message["content"] if "content" in message else message
        key = key if "content" in message else None
    elif hasattr(message, "content"):
        content = message.content
    else:
        content, key = message, None
    text = message_text(content)
    source = None if content is None or isinstance(content, (str, list)) else content
    return text, source, key
