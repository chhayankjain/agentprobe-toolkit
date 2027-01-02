"""Scripted replies for provider SDKs, served as the HTTP response the provider would send.

The Anthropic SDK's Messages API and the OpenAI SDK's Responses API are answered below the
SDK, where it would send its request: the reply goes back as the provider's JSON body or
event stream, and the SDK's own code builds what the app gets from it. So ``create()``,
``stream()``, ``parse()``, raw and streaming responses, the beta namespace and the SDK's
tool runner all work as they do in production, with no copy of the SDK's classes here.

The response never touches a socket: it's handed to a client made for that one request,
with a dummy key and an in-memory transport. The app's client isn't used, so its
credentials, signing (Bedrock, Vertex) and proxy settings aren't either.
"""

from __future__ import annotations

import importlib
import inspect
import json
import re
import time
import uuid
from collections.abc import AsyncIterator, Callable, Iterable, Iterator, Mapping
from typing import Any

from agentprobe._messages import Message, _text as _joined


class AnthropicMessages:
    """Names the Anthropic SDK as the model client in the sweep's notes."""


class OpenAIResponses:
    """Names the OpenAI SDK's Responses API as the model client in the sweep's notes."""


def _plain(value: Any) -> Any:
    """*value* with SDK objects (a reply's content blocks put back in the history) as dicts."""
    if hasattr(value, "model_dump"):
        return _plain(value.model_dump(mode="json", exclude_none=True))
    if isinstance(value, Mapping):
        return {k: _plain(v) for k, v in value.items()}
    if isinstance(value, (str, bytes)) or not isinstance(value, Iterable):
        return value
    return [_plain(v) for v in value]


def _blocks(content: Any) -> list[dict[str, Any]]:
    """Message content as a list of blocks (a string is one text block)."""
    if isinstance(content, str):
        return [{"type": "text", "text": content}]
    if not isinstance(content, list):
        return []
    return [{"type": "text", "text": b} if isinstance(b, str) else b for b in content if b]


def _result_text(content: Any) -> str:
    return content if isinstance(content, str) else _joined(content)


def _object(raw: Any) -> dict[str, Any]:
    """Tool-call arguments as a dict: ``{}`` when they aren't a JSON object."""
    if isinstance(raw, dict):
        return raw
    try:
        value = json.loads(raw or "{}")
    except (TypeError, ValueError):
        return {}
    return value if isinstance(value, dict) else {}


def _calls(message: Any) -> list[tuple[str, str, str]]:
    """(ID, tool, arguments as the model wrote them) for each call the reply asks for."""
    out = [
        (c.get("id"), c["name"], json.dumps(c["args"]))
        for c in getattr(message, "tool_calls", None) or []
    ]
    out += [
        (c.get("id"), c.get("name") or "", c.get("args") or "")
        for c in getattr(message, "invalid_tool_calls", None) or []
    ]
    return [(cid or f"call_{uuid.uuid4().hex[:16]}", name, raw) for cid, name, raw in out]


def _cut(message: Any) -> bool:
    metadata = getattr(message, "response_metadata", None) or {}
    return bool(metadata.get("finish_reason") == "length")


def _sse(events: list[dict[str, Any]]) -> bytes:
    return "".join(f"event: {e['type']}\ndata: {json.dumps(e)}\n\n" for e in events).encode()


# ---- Anthropic: POST /v1/messages --------------------------------------------------------

#: Tools the provider runs itself: no code of the app's is behind them, so they aren't
#: tools the sweep could test. (bash, the text editor, computer use and memory are run by
#: the app, so they stay.)
_ANTHROPIC_SERVER_TOOL = re.compile(
    r"^(web_search|web_fetch|code_execution|tool_search_tool|mcp_toolset|advisor)"
)


def _read_anthropic(body: dict[str, Any], history: dict[str, Any]) -> tuple[list[Message], Any]:
    messages: list[Message] = []
    if body.get("system"):
        messages.append(Message("system", _joined(body["system"])))
    for m in body.get("messages") or []:
        role, blocks = m.get("role"), _blocks(m.get("content"))
        text = "".join(str(b.get("text") or "") for b in blocks if b.get("type") == "text")
        if role == "assistant":
            calls = [
                {
                    "name": b.get("name") or "",
                    "args": _object(b.get("input")),
                    "id": b.get("id") or "",
                    "type": "tool_call",
                }
                for b in blocks
                if b.get("type") == "tool_use"
            ]
            messages.append(Message("ai", text, tool_calls=calls))
        elif role == "system":
            messages.append(Message("system", text))
        else:
            results = [b for b in blocks if b.get("type") == "tool_result"]
            messages += [
                Message(
                    "tool",
                    _result_text(b.get("content")),
                    tool_call_id=b.get("tool_use_id") or "",
                )
                for b in results
            ]
            if len(results) < len(blocks) or not blocks:
                messages.append(Message("human", text))
    request: dict[str, Any] = {}
    tools = [
        t
        for t in body.get("tools") or []
        if not _ANTHROPIC_SERVER_TOOL.match(str(t.get("type") or ""))
    ]
    if tools:
        request["tools"] = tools
    choice = body.get("tool_choice") or {}
    kind = choice.get("type")
    if kind == "tool":
        request["tool_choice"] = {"type": "function", "function": {"name": choice.get("name")}}
    elif kind:
        request["tool_choice"] = {"any": "required"}.get(kind, kind)
    if choice.get("disable_parallel_tool_use"):
        request["parallel_tool_calls"] = False
    fmt = (body.get("output_config") or {}).get("format") or body.get("output_format")
    if isinstance(fmt, dict) and isinstance(fmt.get("schema"), dict):
        request["response_format"] = _json_schema(fmt["schema"].get("title"), fmt["schema"])
    return messages, request


def _json_schema(name: Any, schema: dict[str, Any]) -> dict[str, Any]:
    return {"type": "json_schema", "json_schema": {"name": name or "output", "schema": schema}}


def _finished(raw: str) -> dict[str, Any]:
    """The parameters the model finished writing before its reply was cut off. The API holds
    a parameter back until its value is complete, so the one being written isn't sent."""
    decoder, at = json.JSONDecoder(), 1
    done: dict[str, Any] = {}
    try:
        while True:
            at += len(raw[at:]) - len(raw[at:].lstrip(" \t\r\n,"))
            name, at = decoder.raw_decode(raw, at)
            at = raw.index(":", at) + 1
            at += len(raw[at:]) - len(raw[at:].lstrip())
            value, at = decoder.raw_decode(raw, at)
            if at >= len(raw):  # nothing after it: a number could have had more digits
                return done
            done[name] = value
    except ValueError:
        return done


def _eager(body: dict[str, Any], tool: str) -> bool:
    """The tool's input is streamed as it's written (fine-grained tool streaming), so a
    cut-off reply can stop in the middle of a value."""
    return any(
        t.get("name") == tool and t.get("eager_input_streaming") is True
        for t in body.get("tools") or []
    )


def _write_anthropic(message: Any, body: dict[str, Any], history: dict[str, Any]) -> bytes:
    text, calls = _joined(message.content), _calls(message)
    stop = "max_tokens" if _cut(message) else "tool_use" if calls else "end_turn"
    head: dict[str, Any] = {
        "id": f"msg_agentprobe_{uuid.uuid4().hex[:12]}",
        "type": "message",
        "role": "assistant",
        "model": str(body.get("model") or "agentprobe"),
        "content": [],
        "stop_reason": None,
        "stop_sequence": None,
        "usage": {"input_tokens": 0, "output_tokens": 0},
    }
    if not body.get("stream"):
        content: list[dict[str, Any]] = [{"type": "text", "text": text}] if text else []
        for cid, name, raw in calls:
            args = _finished(raw) if stop == "max_tokens" else _object(raw)
            content.append({"type": "tool_use", "id": cid, "name": name, "input": args})
        return json.dumps({**head, "content": content, "stop_reason": stop}).encode()
    events: list[dict[str, Any]] = [{"type": "message_start", "message": head}]

    def block(start: dict[str, Any], delta: dict[str, Any]) -> None:
        index = sum(e["type"] == "content_block_start" for e in events)
        events.append({"type": "content_block_start", "index": index, "content_block": start})
        events.append({"type": "content_block_delta", "index": index, "delta": delta})
        events.append({"type": "content_block_stop", "index": index})

    if text:
        block({"type": "text", "text": ""}, {"type": "text_delta", "text": text})
    for cid, name, raw in calls:
        if stop == "max_tokens" and not _eager(body, name):
            raw = json.dumps(_finished(raw))[:-1]  # the object was never closed
        block(
            {"type": "tool_use", "id": cid, "name": name, "input": {}},
            {"type": "input_json_delta", "partial_json": raw},
        )
    events.append(
        {
            "type": "message_delta",
            "delta": {"stop_reason": stop, "stop_sequence": None},
            "usage": {"output_tokens": 0},
        }
    )
    events.append({"type": "message_stop"})
    return _sse(events)


# ---- OpenAI: POST /v1/responses ----------------------------------------------------------


def unserved(package: str, body: dict[str, Any], history: dict[str, Any]) -> str | None:
    """What in the request can't be answered as the provider would, or None.

    A custom tool takes free text instead of JSON arguments: the model answers it with
    another kind of call, which isn't scripted here. A reference to an item no reply here
    had would leave a hole in the conversation."""
    if package != "openai":
        return None
    for t in body.get("tools") or []:
        if t.get("type") == "custom":
            return (
                f"a custom tool ({str(t.get('name') or '')!r}), and it answers function tools only"
            )
    for item in _items(body):
        if _item_kind(item) == "item_reference" and _item_key(item) not in history:
            return "a reference to an item that isn't in this run's replies"
    return None


def _items(body: dict[str, Any]) -> list[dict[str, Any]]:
    items = body.get("input") or []
    return [{"role": "user", "content": items}] if isinstance(items, str) else items


def _item_kind(item: dict[str, Any]) -> str:
    # The SDK lets a reference leave its type out: an ID and nothing else.
    return str(item.get("type") or ("item_reference" if set(item) == {"id"} else "message"))


def _item_key(item: dict[str, Any]) -> str:
    """Where the history keeps a reply's output item, for a later reference to it."""
    return f"item {item.get('id')}"


def _stored(body: dict[str, Any], history: dict[str, Any]) -> list[Message]:
    """The conversation the provider would keep: the earlier turns and this request's input,
    without ``instructions``, which count for one request only."""
    # The app sends only the new items when it names an earlier response.
    earlier = body.get("previous_response_id") or _conversation(body)
    messages: list[Message] = list(history.get(str(earlier), []))
    for item in _items(body):
        if _item_kind(item) == "item_reference":
            item = history.get(_item_key(item), item)
        kind = _item_kind(item)
        if kind == "message":
            role = {"assistant": "ai", "system": "system", "developer": "system"}.get(
                str(item.get("role")), "human"
            )
            messages.append(Message(role, _joined(item.get("content"))))
        elif kind in ("function_call", "custom_tool_call"):
            call = {
                "name": item.get("name") or "",
                "args": _object(item.get("arguments")),
                "id": item.get("call_id") or "",
                "type": "tool_call",
            }
            if not messages or messages[-1].type != "ai":
                messages.append(Message("ai", ""))
            messages[-1] = messages[-1].model_copy(
                update={"tool_calls": [*messages[-1].tool_calls, call]}
            )
        elif kind in ("function_call_output", "custom_tool_call_output"):
            messages.append(
                Message(
                    "tool",
                    _result_text(item.get("output")),
                    tool_call_id=item.get("call_id") or "",
                )
            )
    return messages


def _read_responses(body: dict[str, Any], history: dict[str, Any]) -> tuple[list[Message], Any]:
    messages = _stored(body, history)
    if body.get("instructions"):
        messages.insert(0, Message("system", _joined(body["instructions"])))
    request = {
        k: body[k]
        for k in ("tools", "tool_choice", "parallel_tool_calls")
        if body.get(k) is not None
    }
    fmt = (body.get("text") or {}).get("format") or {}
    if fmt.get("type") == "json_schema":
        request["response_format"] = _json_schema(fmt.get("name"), fmt.get("schema") or {})
    elif fmt.get("type") == "json_object":
        request["response_format"] = {"type": "json_object"}
    return messages, request


def _conversation(body: dict[str, Any]) -> Any:
    conversation = body.get("conversation")
    return conversation.get("id") if isinstance(conversation, dict) else conversation


def _write_responses(message: Any, body: dict[str, Any], history: dict[str, Any]) -> bytes:
    text, calls, cut = _joined(message.content), _calls(message), _cut(message)
    status = "incomplete" if cut else "completed"
    output: list[dict[str, Any]] = []
    if text:
        part = {"type": "output_text", "text": text, "annotations": [], "logprobs": []}
        output.append(
            {
                "type": "message",
                "id": f"msg_{uuid.uuid4().hex[:16]}",
                "role": "assistant",
                "status": "completed",
                "content": [part],
            }
        )
    output += [
        {
            "type": "function_call",
            "id": f"fc_{uuid.uuid4().hex[:16]}",
            "call_id": cid,
            "name": name,
            "arguments": raw,
            "status": status,
        }
        for cid, name, raw in calls
    ]
    response: dict[str, Any] = {
        "id": f"resp_agentprobe_{uuid.uuid4().hex[:12]}",
        "object": "response",
        "created_at": int(time.time()),
        "status": status,
        "model": str(body.get("model") or "agentprobe"),
        "output": output,
        "error": None,
        "incomplete_details": {"reason": "max_output_tokens"} if cut else None,
        "instructions": body.get("instructions"),
        "metadata": body.get("metadata") or {},
        "parallel_tool_calls": body.get("parallel_tool_calls") is not False,
        "previous_response_id": body.get("previous_response_id"),
        "temperature": 1.0,
        "tool_choice": body.get("tool_choice") or "auto",
        "tools": body.get("tools") or [],
        "top_p": 1.0,
        "usage": {
            "input_tokens": 0,
            "input_tokens_details": {"cached_tokens": 0},
            "output_tokens": 0,
            "output_tokens_details": {"reasoning_tokens": 0},
            "total_tokens": 0,
        },
    }
    kept = [
        *_stored(body, history),
        Message(
            "ai",
            text,
            tool_calls=[
                {"name": n, "args": _object(raw), "id": cid, "type": "tool_call"}
                for cid, n, raw in calls
            ],
            # The provider keeps this reply itself, so a call it cut off isn't the app's to answer.
            response_metadata={"stored_cut_off": cut},
        ),
    ]
    for key in (response["id"], _conversation(body)):
        if key:
            history[str(key)] = kept
    history.update({_item_key(item): item for item in output})
    if not body.get("stream"):
        return json.dumps(response).encode()

    started: dict[str, Any] = {
        **response,
        "status": "in_progress",
        "output": [],
        "incomplete_details": None,
    }
    events: list[dict[str, Any]] = [
        {"type": "response.created", "response": started},
        {"type": "response.in_progress", "response": started},
    ]
    for index, item in enumerate(output):
        at = {"output_index": index, "item_id": item["id"]}
        if item["type"] == "message":
            empty: dict[str, Any] = {"status": "in_progress", "content": []}
            part = item["content"][0]
            within = {**at, "content_index": 0}
            deltas = [
                {
                    "type": "response.content_part.added",
                    **within,
                    "part": {**part, "text": ""},
                },
                {
                    "type": "response.output_text.delta",
                    **within,
                    "delta": part["text"],
                    "logprobs": [],
                },
                {
                    "type": "response.output_text.done",
                    **within,
                    "text": part["text"],
                    "logprobs": [],
                },
                {"type": "response.content_part.done", **within, "part": part},
            ]
        else:
            empty = {"status": "in_progress", "arguments": ""}
            raw = item["arguments"]
            deltas = [{"type": "response.function_call_arguments.delta", **at, "delta": raw}]
            if not cut:
                deltas.append(
                    {
                        "type": "response.function_call_arguments.done",
                        **at,
                        "name": item["name"],
                        "arguments": raw,
                    }
                )
        events.append(
            {
                "type": "response.output_item.added",
                "output_index": index,
                "item": {**item, **empty},
            }
        )
        events += deltas
        events.append({"type": "response.output_item.done", "output_index": index, "item": item})
    events.append({"type": f"response.{status}", "response": response})
    return _sse([{**e, "sequence_number": n} for n, e in enumerate(events)])


# ---- serving -----------------------------------------------------------------------------


class Endpoint:
    """One SDK endpoint the intercept answers."""

    def __init__(
        self,
        owner: Any,
        read: Callable[[dict[str, Any], dict[str, Any]], tuple[list[Message], Any]],
        write: Callable[[Any, dict[str, Any], dict[str, Any]], bytes],
    ) -> None:
        self.owner = owner
        self.read = read
        self.write = write


_ENDPOINTS = {
    ("anthropic", "/messages"): Endpoint(AnthropicMessages(), _read_anthropic, _write_anthropic),
    ("openai", "/responses"): Endpoint(OpenAIResponses(), _read_responses, _write_responses),
}


def endpoint(package: str, path: str) -> Endpoint | None:
    return _ENDPOINTS.get((package, path))


def request_body(options: Any) -> dict[str, Any]:
    """The JSON body the SDK was about to send (``extra_body=`` included)."""
    body = _plain(getattr(options, "json_data", None))
    extra = _plain(getattr(options, "extra_json", None))
    return {**(body if isinstance(body, dict) else {}), **(extra if extra else {})}


def _http_library(package: str) -> Any:
    base = importlib.import_module(f"{package}._base_client")
    return getattr(base, "httpx2", None) or base.httpx


def chat_stream_response(chunks: Iterable[dict[str, Any]], *, is_async: bool) -> Any:
    """The raw Chat Completions response. Looking at its headers must not read the reply."""
    http = _http_library("openai")

    def events() -> Iterator[bytes]:
        for chunk in chunks:
            data = json.dumps(chunk)
            yield f"data: {data}\n\n".encode()
        yield b"data: [DONE]\n\n"

    async def aevents() -> AsyncIterator[bytes]:
        for event in events():
            yield event

    return http.Response(
        200,
        headers={"content-type": "text/event-stream"},
        request=http.Request("POST", "http://agentprobe.invalid/chat/completions"),
        content=aevents() if is_async else events(),
    )


def offline_client(package: str, is_async: bool, content: bytes, stream: bool) -> Any:
    """An SDK client whose next request gets *content*, from memory."""
    sdk = importlib.import_module(package)
    http = _http_library(package)
    kind = "text/event-stream" if stream else "application/json"
    request_id = f"req_agentprobe_{uuid.uuid4().hex[:12]}"
    headers = {"content-type": kind, "request-id": request_id, "x-request-id": request_id}

    def respond(request: Any) -> Any:
        return http.Response(200, headers=headers, content=content)

    # trust_env=False: a proxy named in the environment would replace this transport.
    client_cls = http.AsyncClient if is_async else http.Client
    transport = client_cls(transport=http.MockTransport(respond), trust_env=False)
    name = {"anthropic": "Anthropic", "openai": "OpenAI"}[package]
    sdk_cls = getattr(sdk, f"Async{name}" if is_async else name)
    options: dict[str, Any] = {}
    if "open_telemetry" in inspect.signature(sdk_cls).parameters:
        options["open_telemetry"] = False  # the app's traces don't get scripted requests
    client = sdk_cls(
        api_key="agentprobe-offline",
        base_url="http://agentprobe.invalid",
        max_retries=0,
        http_client=transport,
        **options,
    )
    # The async clients detect the platform on a worker thread, which would count as work
    # the block left running and keep the intercept installed.
    client._platform = "Unknown"
    return client
