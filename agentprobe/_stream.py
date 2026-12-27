"""Reading a streamed answer: what an agent that yields its reply gave the user.

Parsing is strict. Text comes only from shapes whose meaning is known; anything else is
recorded as unparsed and never turned into text with ``str()``, so a stream of internal
events can't pass for a non-empty reply.
"""

from __future__ import annotations

import json
import re
from collections.abc import AsyncIterator, Iterator
from dataclasses import dataclass, field
from typing import Any

from agentprobe._text import message_text

#: How many items a stream may yield before AgentProbe stops reading it.
MAX_ITEMS = 100_000

#: LangGraph's stream modes: with several at once (``stream_mode=["updates", "messages"]``)
#: each item is ``(mode, payload)``, and with ``subgraphs=True`` the namespace comes first.
_TEXT_MODES = ("values", "updates", "messages")
_OTHER_MODES = ("custom", "debug", "tasks", "checkpoints", "events")

#: A server-sent-events line (``data: …``, ``event: …``, a ``:`` comment).
_SSE_LINE = re.compile(r"^(?:(?:data|event|id|retry):|:)")

_BINARY = (bytes, bytearray, memoryview)


@dataclass
class StreamedOutput:
    """What a streaming agent (a generator, an async generator, a LangGraph stream)
    yielded, as AgentProbe read it. It is the result's ``raw_output``.

    ``text`` is the answer: the streamed text chunks joined, or, for a stream of state
    snapshots or node updates, the last assistant message. ``unparsed`` names the type of
    each item AgentProbe couldn't read (at most 20, in order); those never become text."""

    items: list[Any] = field(default_factory=list)
    text: str = ""
    unparsed: list[str] = field(default_factory=list)
    truncated: bool = False
    _chunks: list[str] = field(default_factory=list, repr=False)
    _snapshot: str | None = field(default=None, repr=False)
    #: Some text came from a message's ``content`` field, so ``redact_keys`` naming
    #: ``content`` applies to the answer, as for a non-streamed message.
    _from_content: bool = field(default=False, repr=False)

    def _add(self, item: Any) -> None:
        self.items.append(item)
        if not _read(item, self):
            self._unparsed(item)

    def _unparsed(self, item: Any) -> None:
        if len(self.unparsed) < 20:
            self.unparsed.append(_type_name(item))

    def _finish(self) -> StreamedOutput:
        chunks = "".join(self._chunks)
        self.text = chunks if chunks else (self._snapshot or "")
        return self

    def __str__(self) -> str:
        return self.text


def is_stream(value: Any) -> bool:
    import inspect

    return inspect.isgenerator(value) or inspect.isasyncgen(value)


def consume(stream: Iterator[Any]) -> StreamedOutput:
    out = StreamedOutput()
    for item in stream:
        out._add(item)
        if len(out.items) >= MAX_ITEMS:
            out.truncated = True
            _close(stream)
            break
    return out._finish()


async def aconsume(stream: AsyncIterator[Any]) -> StreamedOutput:
    out = StreamedOutput()
    async for item in stream:
        out._add(item)
        if len(out.items) >= MAX_ITEMS:
            out.truncated = True
            aclose = getattr(stream, "aclose", None)
            if aclose is not None:
                await aclose()
            break
    return out._finish()


def _close(stream: Any) -> None:
    close = getattr(stream, "close", None)
    if close is not None:
        close()


def _type_name(item: Any) -> str:
    if isinstance(item, dict):
        keys = ", ".join(repr(k) for k in list(item)[:4])
        return f"dict with keys {keys}" if keys else "empty dict"
    if isinstance(item, tuple):
        return f"tuple of {len(item)}"
    return type(item).__name__


def _is_assistant(message: Any) -> bool:
    kind = getattr(message, "type", None)
    if isinstance(kind, str):
        return kind in ("ai", "AIMessageChunk")
    if isinstance(message, dict):
        return message.get("role") == "assistant"
    return False


def _message_text(message: Any, out: StreamedOutput) -> str | None:
    """A message's text, or None when its content isn't text (binary data, a number):
    that is never turned into text with str()."""
    content = message.get("content") if isinstance(message, dict) else message.content
    if content is None or isinstance(content, (str, list)):
        out._from_content = True
        return message_text(content)
    return None


def _last_answer(messages: Any, out: StreamedOutput) -> str | None:
    """The answer in a state snapshot's ``messages``: the last message, as ``p.run`` reads
    a non-streamed result."""
    if isinstance(messages, (list, tuple)):
        if not messages:
            return ""
        messages = messages[-1]
    if isinstance(messages, str):
        return messages
    if isinstance(messages, dict) and "content" in messages or hasattr(messages, "content"):
        return _message_text(messages, out)
    return None


def _chunk(out: StreamedOutput, message: Any) -> bool:
    text = _message_text(message, out)
    if text is None:
        return False
    out._chunks.append(text)
    return True


def _read(item: Any, out: StreamedOutput) -> bool:
    """Take *item*'s text into *out*; False when its shape is unknown."""
    if item is None:
        return True  # nothing to read, nothing hidden
    if isinstance(item, str):
        return _read_text(item, out)
    if isinstance(item, _BINARY):
        # Bytes are read only as server-sent events in UTF-8, never decoded otherwise.
        try:
            text = bytes(item).decode("utf-8")
        except UnicodeDecodeError:
            return False
        return _is_sse(text) and _read_sse(text, out)
    if isinstance(item, tuple):
        return _read_tuple(item, out)
    if hasattr(item, "choices"):
        # An OpenAI chat-completion chunk: the delta's text.
        for choice in getattr(item, "choices", None) or []:
            delta = getattr(choice, "delta", None) or getattr(choice, "message", None)
            content = getattr(delta, "content", None)
            if isinstance(content, str):
                out._from_content = True
                out._chunks.append(content)
        return True
    if hasattr(item, "content") and isinstance(getattr(item, "type", None), str):
        # A LangChain message or chunk; only the assistant's text is the answer.
        return _chunk(out, item) if _is_assistant(item) else True
    if isinstance(item, dict):
        return _read_dict(item, out)
    return False


def _read_tuple(item: tuple[Any, ...], out: StreamedOutput) -> bool:
    # subgraphs=True: (namespace, payload) or (namespace, mode, payload).
    if item and isinstance(item[0], tuple) and all(isinstance(n, str) for n in item[0]):
        return len(item) in (2, 3) and _read(item[1] if len(item) == 2 else item[1:], out)
    if len(item) == 2 and isinstance(item[0], str) and item[0] in _TEXT_MODES:
        mode, payload = item
        return _read(payload, out) if mode != "messages" else _read_tuple(payload, out)
    if len(item) == 2 and isinstance(item[0], str) and item[0] in _OTHER_MODES:
        return False  # events of the graph, not the answer: listed, never read as text
    if len(item) == 2 and isinstance(item[1], dict):
        # LangGraph's "messages" stream mode: (message chunk, metadata).
        message = item[0]
        if hasattr(message, "content"):
            return _chunk(out, message) if _is_assistant(message) else True
    return False


def _is_sse(text: str) -> bool:
    lines = [line for line in text.splitlines() if line.strip()]
    return bool(lines) and all(_SSE_LINE.match(line) for line in lines)


def _read_text(text: str, out: StreamedOutput) -> bool:
    if _is_sse(text):
        return _read_sse(text, out)
    out._chunks.append(text)
    return True


def _read_sse(text: str, out: StreamedOutput) -> bool:
    """Server-sent events: each ``data:`` payload. ``[DONE]`` ends the stream; JSON is read
    by the same rules as any item (an OpenAI chunk, an assistant message); plain text is
    text. JSON of an unknown shape isn't read."""
    for line in text.splitlines():
        if not line.startswith("data:"):
            continue  # event names, IDs, comments
        data = line[5:].removeprefix(" ")
        if data.strip() == "[DONE]":
            continue
        try:
            value = json.loads(data)
        except ValueError:
            out._chunks.append(data)
            continue
        if isinstance(value, str):
            out._chunks.append(value)
        elif not (isinstance(value, dict) and _read_dict(value, out)):
            return False
    return True


def _read_choices(choices: Any, out: StreamedOutput) -> bool:
    if not isinstance(choices, list):
        return False
    for choice in choices:
        if not isinstance(choice, dict):
            return False
        delta = choice.get("delta") or choice.get("message") or {}
        content = delta.get("content") if isinstance(delta, dict) else None
        if isinstance(content, str):
            out._from_content = True
            out._chunks.append(content)
    return True


def _read_dict(item: dict[str, Any], out: StreamedOutput) -> bool:
    if "choices" in item:
        return _read_choices(item["choices"], out)  # an OpenAI chunk as JSON
    if "output" in item:
        value = item["output"]
        if isinstance(value, str):
            out._snapshot = value
            return True
        if hasattr(value, "content") or (
            isinstance(value, dict) and value.get("role") == "assistant" and "content" in value
        ):
            text = _message_text(value, out)
            if text is None:
                return False
            out._snapshot = text
            return True
        return False
    if "messages" in item:
        answer = _last_answer(item["messages"], out)
        if answer is None:
            return False
        out._snapshot = answer
        return True
    if "role" in item and "content" in item:
        return _chunk(out, item) if item.get("role") == "assistant" else True
    values = list(item.values())
    if values and all(v is None or isinstance(v, dict) for v in values):
        # LangGraph's "updates" mode: {node: update}; a node that returned nothing gives
        # None. Known only when some node returned nothing or updated messages.
        updates = [v for v in values if isinstance(v, dict) and "messages" in v]
        if not updates and None not in values:
            return False
        for update in updates:
            messages = update["messages"]
            messages = list(messages) if isinstance(messages, (list, tuple)) else [messages]
            for m in messages:
                if _is_assistant(m):
                    text = _message_text(m, out)
                    if text is None:
                        out._unparsed(m)
                    else:
                        out._snapshot = text
                elif not (
                    isinstance(getattr(m, "type", None), str)
                    or (isinstance(m, dict) and isinstance(m.get("role"), str))
                ):
                    out._unparsed(m)  # a message of no kind it knows: listed, not dropped
        return True
    return False
