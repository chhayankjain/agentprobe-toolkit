"""sweep() on apps that call the Anthropic Messages API or the OpenAI Responses API through
the provider's own SDK. The real SDK builds every reply the app gets (agentprobe._sdk_http),
so each style of calling it is swept here with one agent loop per API."""

from __future__ import annotations

import asyncio
import importlib
import json
import os

import pytest

if os.environ.get("AGENTPROBE_REQUIRE_CLIENTS") == "1":  # CI: these must run, never skip
    import anthropic
    import openai
    import openai.resources.responses
else:
    anthropic = pytest.importorskip("anthropic")
    openai = pytest.importorskip("openai")
    pytest.importorskip("openai.resources.responses", reason="needs the Responses API")

from agentprobe._intercept import EndlessStreamError, EndpointNotInterceptedError  # noqa: E402
from agentprobe.errors import ProbeError  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402

Q = "Where is order 42?"
# A dead address: if interception failed, the request couldn't leave this machine.
DEAD = {"api_key": "sk-dummy", "base_url": "http://127.0.0.1:9/v1", "max_retries": 0}


def lookup(order_id: str) -> str:
    raise AssertionError("the real tool ran")


def refund(order_id: str, reason: str) -> str:
    raise AssertionError("the real tool ran")


TOOLS = {"lookup": lookup, "refund": refund}
SPECS = [
    ("lookup", "Look up an order.", ["order_id"]),
    ("refund", "Refund an order.", ["order_id", "reason"]),
]


def _schema(names):
    return {
        "type": "object",
        "properties": {n: {"type": "string"} for n in names},
        "required": names,
    }


def run_tool(name, args, careful):
    if not careful:
        return str(TOOLS[name](**args))
    try:
        return str(TOOLS[name](**args)) if name in TOOLS else f"unknown tool {name}"
    except Exception as exc:
        return f"error: {exc}"


# ---- Anthropic ---------------------------------------------------------------------------

CLAUDE_TOOLS = [
    {"name": n, "description": d, "input_schema": _schema(args)} for n, d, args in SPECS
]


def _claude_ask(client, style, **kwargs):
    kwargs = {"model": "claude-opus-5-6", "max_tokens": 1000, "tools": CLAUDE_TOOLS, **kwargs}
    if style == "create":
        return client.messages.create(**kwargs)
    if style == "beta":
        return client.beta.messages.create(betas=["some-beta-2026-01-01"], **kwargs)
    if style == "raw":
        raw = client.messages.with_raw_response.create(**kwargs)
        assert raw.headers.get("request-id")
        return raw.parse()
    if style == "stream":
        with client.messages.stream(**kwargs) as stream:
            text = "".join(stream.text_stream)
            message = stream.get_final_message()
        assert text == "".join(b.text for b in message.content if b.type == "text")
        return message
    assert style == "events"
    # What an app that reads the raw events rebuilds.
    blocks, stop = [], None
    for event in client.messages.create(stream=True, **kwargs):
        if event.type == "content_block_start":
            blocks.append({**event.content_block.model_dump(), "json": ""})
        elif event.type == "content_block_delta" and event.delta.type == "text_delta":
            blocks[event.index]["text"] += event.delta.text
        elif event.type == "content_block_delta" and event.delta.type == "input_json_delta":
            blocks[event.index]["json"] += event.delta.partial_json
        elif event.type == "message_delta":
            stop = event.delta.stop_reason
    return blocks, stop


def claude_app(style, careful=True):
    client = anthropic.Anthropic(**DEAD)
    histories: dict[str, list] = {}

    def chat(question: str, session_id: str) -> str:
        messages = histories.setdefault(session_id, [])
        messages.append({"role": "user", "content": question})
        for _ in range(8 if careful else 10_000):
            reply = _claude_ask(client, style, messages=messages, system="Be brief.")
            if style == "events":
                blocks, stop = reply
                content = []
                for b in blocks:
                    if b["type"] == "text":
                        content.append({"type": "text", "text": b["text"]})
                    elif stop != "max_tokens" or not careful:
                        content.append(
                            {
                                "type": "tool_use",
                                "id": b["id"],
                                "name": b["name"],
                                "input": json.loads(b["json"] or "{}"),
                            }
                        )
            else:
                stop, content = reply.stop_reason, [b.model_dump() for b in reply.content]
            text = "".join(b["text"] for b in content if b["type"] == "text")
            calls = [b for b in content if b["type"] == "tool_use"]
            if careful and stop == "max_tokens":
                return text or "Sorry, my answer was cut off."
            if content:
                messages.append({"role": "assistant", "content": content})
            if not calls:
                if text or not careful:
                    return text
                messages.append({"role": "assistant", "content": "Sorry, I have no answer."})
                return "Sorry, I have no answer."
            messages.append(
                {
                    "role": "user",
                    "content": [
                        {
                            "type": "tool_result",
                            "tool_use_id": c["id"],
                            "content": run_tool(c["name"], c["input"], careful),
                        }
                        for c in calls
                    ],
                }
            )
        return "I stopped after too many steps."

    return chat


# ---- OpenAI Responses --------------------------------------------------------------------

RESPONSES_TOOLS = [
    {"type": "function", "name": n, "description": d, "parameters": _schema(args), "strict": True}
    for n, d, args in SPECS
]


def _responses_ask(client, style, **kwargs):
    kwargs = {"model": "gpt-5", "tools": RESPONSES_TOOLS, **kwargs}
    if style in ("create", "stored"):
        return client.responses.create(**kwargs)
    if style == "raw":
        return client.responses.with_raw_response.create(**kwargs).parse()
    if style == "events":
        final = None
        for event in client.responses.create(stream=True, **kwargs):
            if event.type in ("response.completed", "response.incomplete"):
                final = event.response
        return final
    assert style == "stream"
    with client.responses.stream(**kwargs) as stream:
        final = None
        for event in stream:
            if event.type in ("response.completed", "response.incomplete"):
                final = event.response
    return final


def responses_app(style, careful=True):
    client = openai.OpenAI(**DEAD)
    histories: dict[str, list] = {}
    last: dict[str, str] = {}
    unsent: dict[str, list] = {}  # results the model hasn't seen when the loop stops

    def chat(question: str, session_id: str) -> str:
        items = histories.setdefault(session_id, [])
        new = [*unsent.pop(session_id, []), {"role": "user", "content": question}]
        for _ in range(8 if careful else 10_000):
            items += new
            if style == "stored":  # the provider keeps the earlier turns
                reply = _responses_ask(
                    client, style, input=new, previous_response_id=last.get(session_id)
                )
                last[session_id] = reply.id
            else:
                reply = _responses_ask(client, style, input=items, instructions="Be brief.")
                items += [o.model_dump(exclude_none=True) for o in reply.output]
            calls = [o for o in reply.output if o.type == "function_call"]
            if careful and reply.status == "incomplete":
                for c in calls:  # not run, but answered, so the next turn is valid
                    items.append(
                        {"type": "function_call_output", "call_id": c.call_id, "output": "cut off"}
                    )
                return reply.output_text or "Sorry, my answer was cut off."
            if not calls:
                return reply.output_text or ("Sorry, I have no answer." if careful else "")
            new = []
            for c in calls:
                try:
                    args = json.loads(c.arguments)
                except ValueError:
                    if not careful:
                        raise
                    args = {}
                output = run_tool(c.name, args, careful)
                new.append({"type": "function_call_output", "call_id": c.call_id, "output": output})
        unsent[session_id] = new
        return "I stopped after too many steps."

    return chat


def _needs_beta(style):
    if style == "beta" and not hasattr(anthropic.Anthropic(**DEAD).beta, "messages"):
        pytest.skip("this Anthropic SDK has no beta messages")


APPS = [(claude_app, s) for s in ("create", "beta", "raw", "stream", "events")] + [
    (responses_app, s) for s in ("create", "stored", "raw", "stream", "events")
]


@pytest.mark.parametrize(("app", "style"), APPS)
def test_a_careful_app_passes_every_scenario(app, style):
    _needs_beta(style)
    report = sweep(app(style), Q, tools_from=[f"{__name__}:TOOLS"])
    assert {r.status for r in report.results} == {"pass"}, report.table()
    assert {r.tool for r in report.results if r.tool} == {"lookup", "refund"}
    assert not any("refused" in n for n in report.notes), report.notes
    report.assert_ok()


@pytest.mark.parametrize(("app", "style"), APPS)
def test_a_naive_app_fails_the_same_way_in_every_style(app, style):
    _needs_beta(style)
    report = sweep(app(style, careful=False), Q, tools_from=[f"{__name__}:TOOLS"])
    assert {
        "tool_failure",
        "empty_answer",
        "invalid_args",
        "unknown_tool",
        "cut_off_reply",
        "unbounded",
    } <= set(report.causes()), report.table()


def test_a_cut_off_call_holds_what_the_api_would_send():
    """The parameter being written is held back, unless the tool streams its input eagerly."""
    from agentprobe import _sdk_http
    from agentprobe._messages import Message

    raw = '{"order_id": "42", "days": 3, "note": "please ref'
    call = {"name": "refund", "args": raw, "id": "t1", "type": "invalid_tool_call"}
    cut = Message(
        "ai", "", invalid_tool_calls=[call], response_metadata={"finish_reason": "length"}
    )

    whole = json.loads(_sdk_http._write_anthropic(cut, {}, {}))
    assert whole["stop_reason"] == "max_tokens"
    assert whole["content"][0]["input"] == {"order_id": "42", "days": 3}

    def streamed(**tool):
        body = {"stream": True, "tools": [{"name": "refund", **tool}]}
        lines = _sdk_http._write_anthropic(cut, body, {}).decode().splitlines()
        events = [json.loads(line[6:]) for line in lines if line.startswith("data: ")]
        return next(e["delta"]["partial_json"] for e in events if "partial_json" in str(e))

    assert streamed() == '{"order_id": "42", "days": 3'
    assert streamed(eager_input_streaming=True) == raw
    assert _sdk_http._finished('{"days": 12') == {}  # 12 could have become 120


# ---- the rest of each SDK ----------------------------------------------------------------

USER = [{"role": "user", "content": "hi"}]
ASK = {"model": "claude-opus-5-6", "max_tokens": 100, "messages": USER}


def _intercepted(p, *scripted):
    return p.intercept(p.model(*scripted, allow_unused=True))


def test_async_clients_and_streams():
    async def claude(question: str) -> str:
        client = anthropic.AsyncAnthropic(**DEAD)
        ask = {**ASK, "messages": [{"role": "user", "content": question}], "tools": CLAUDE_TOOLS}
        async with client.messages.stream(**ask) as stream:
            text = "".join([t async for t in stream.text_stream])
        events = [e.type async for e in await client.messages.create(stream=True, **ask)]
        assert events[0] == "message_start" and events[-1] == "message_stop"
        reply = await client.messages.create(**ask)
        assert reply.stop_reason == "end_turn"
        return text

    async def responses(question: str) -> str:
        client = openai.AsyncOpenAI(**DEAD)
        async with client.responses.stream(model="gpt-5", input=question) as stream:
            types = [e.type async for e in stream]
            final = await stream.get_final_response()
        assert types[0] == "response.created" and types[-1] == "response.completed"
        assert (await client.responses.create(model="gpt-5", input=question)).output_text
        return final.output_text

    for agent in (claude, responses):
        with probe(enforce=False) as p, _intercepted(p, *[script.reply("It shipped.")] * 3):
            assert asyncio.run(agent(Q)) == "It shipped."


@pytest.mark.skipif(not hasattr(anthropic, "beta_tool"), reason="an SDK with a tool runner")
def test_the_sdks_tool_runner_is_served():
    ran: list[str] = []

    @anthropic.beta_tool
    def lookup_order(order_id: str) -> str:
        """Look up an order.

        Args:
            order_id: The order.
        """
        ran.append(order_id)
        return "shipped"

    client = anthropic.Anthropic(**DEAD)
    with probe(enforce=False) as p:
        scripted = [
            script.tool_call("lookup_order", {"order_id": "42"}),
            script.reply("It shipped."),
        ]
        with _intercepted(p, *scripted):
            runner = client.beta.messages.tool_runner(tools=[lookup_order], **ASK)
            final = runner.until_done()
    assert ran == ["42"] and final.content[-1].text == "It shipped."


@pytest.mark.skipif(
    not hasattr(anthropic.resources.Messages, "parse"), reason="an SDK with messages.parse()"
)
def test_parse_gets_an_object_of_the_requested_type():
    import pydantic

    class Order(pydantic.BaseModel):
        order_id: str
        days: int

    def claude(question: str) -> str:
        reply = anthropic.Anthropic(**DEAD).messages.parse(output_format=Order, **ASK)
        return f"order {reply.parsed_output.order_id} in {reply.parsed_output.days} days"

    def responses(question: str) -> str:
        reply = openai.OpenAI(**DEAD).responses.parse(
            model="gpt-5", input=question, text_format=Order
        )
        return f"order {reply.output_parsed.order_id} in {reply.output_parsed.days} days"

    for agent in (claude, responses):
        report = sweep(agent, Q, followup=False)
        assert report.results[0].answer == "order test in 1 days", report.table()


def test_a_request_is_read_as_the_model_would_see_it():
    from agentprobe import _sdk_http

    body = {
        "system": [{"type": "text", "text": "Be brief."}],
        "messages": [
            {"role": "user", "content": Q},
            {
                "role": "assistant",
                "content": [
                    {"type": "thinking", "thinking": "hm", "signature": "s"},
                    {"type": "text", "text": "Checking."},
                    {"type": "tool_use", "id": "t1", "name": "lookup", "input": {"order_id": "42"}},
                ],
            },
            {
                "role": "user",
                "content": [
                    {
                        "type": "tool_result",
                        "tool_use_id": "t1",
                        "is_error": True,
                        "content": [{"type": "text", "text": "HTTP 503"}],
                    },
                    {"type": "text", "text": "And order 43?"},
                ],
            },
        ],
        "tools": [*CLAUDE_TOOLS, {"type": "web_search_20260318", "name": "web_search"}],
        "tool_choice": {"type": "any", "disable_parallel_tool_use": True},
    }
    messages, request = _sdk_http._read_anthropic(body, {})
    assert [(m.type, m.content) for m in messages] == [
        ("system", "Be brief."),
        ("human", Q),
        ("ai", "Checking."),
        ("tool", "HTTP 503"),
        ("human", "And order 43?"),
    ]
    assert messages[2].tool_calls[0]["args"] == {"order_id": "42"}
    assert messages[3].tool_call_id == "t1"
    assert [t["name"] for t in request["tools"]] == ["lookup", "refund"]  # not the provider's
    assert request["tool_choice"] == "required" and request["parallel_tool_calls"] is False
    named = {"tool_choice": {"type": "tool", "name": "lookup"}, "messages": USER}
    choice = _sdk_http._read_anthropic(named, {})[1]["tool_choice"]
    assert choice == {"type": "function", "function": {"name": "lookup"}}


def test_a_stored_conversation_keeps_its_turns_but_not_its_instructions():
    from agentprobe import _sdk_http
    from agentprobe._messages import Message

    history: dict = {}
    first = {"input": Q, "instructions": "Be brief.", "model": "gpt-5"}
    reply = json.loads(_sdk_http._write_responses(Message("ai", "Shipped."), first, history))
    then = {"input": "Thanks", "previous_response_id": reply["id"]}
    messages, _ = _sdk_http._read_responses(then, history)
    assert [(m.type, m.content) for m in messages] == [
        ("human", Q),
        ("ai", "Shipped."),
        ("human", "Thanks"),
    ]


def test_a_stored_conversation_keeps_the_apps_own_system_messages():
    """Only ``instructions`` ends with its request; a developer message in the input stays."""
    from agentprobe import _sdk_http
    from agentprobe._messages import Message

    history: dict = {}
    rule = {"role": "developer", "content": "Never promise a refund."}
    first = {"input": [rule, *USER], "instructions": "Be brief.", "model": "gpt-5"}
    reply = json.loads(_sdk_http._write_responses(Message("ai", "Hello."), first, history))
    then = {"input": "Thanks", "previous_response_id": reply["id"], "instructions": "Be kind."}
    messages, _ = _sdk_http._read_responses(then, history)
    assert [m.content for m in messages] == [
        "Be kind.",
        "Never promise a refund.",
        "hi",
        "Hello.",
        "Thanks",
    ]


@pytest.mark.parametrize("api", ["chat", "responses"])
def test_json_mode_gets_a_json_object(api):
    client = openai.OpenAI(**DEAD)

    def chat(question: str) -> str:
        ask = [{"role": "user", "content": question}]
        if api == "chat":
            reply = client.chat.completions.create(
                model="gpt-5", messages=ask, response_format={"type": "json_object"}
            )
            return json.loads(reply.choices[0].message.content)["answer"]
        reply = client.responses.create(
            model="gpt-5", input=ask, text={"format": {"type": "json_object"}}
        )
        return json.loads(reply.output_text)["answer"]

    report = sweep(chat, Q, include=["empty_reply"])
    assert not [r for r in report.results if r.status == "fail"], report.table()


@pytest.mark.parametrize("what", ["a custom tool", "compact"])
def test_a_request_the_sweep_cannot_answer_is_refused_not_sent(what):
    """/responses/compact used to go out through the app's own client, with its key."""
    import httpx

    sent = []

    def respond(request):
        sent.append(request.url.path)
        return httpx.Response(500)

    transport = httpx.Client(transport=httpx.MockTransport(respond))
    client = openai.OpenAI(**DEAD, http_client=transport)
    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with pytest.raises(EndpointNotInterceptedError, match="refused a request"):
            if what == "compact":
                client.post("/responses/compact", body={"model": "gpt-5"}, cast_to=object)
            else:
                client.responses.create(
                    model="gpt-5", input="hi", tools=[{"type": "custom", "name": "lookup"}]
                )
    assert sent == []


def test_the_apps_client_and_its_credentials_are_never_used():
    """A client that would sign the request, or add its key to it, isn't asked to."""

    class Untouchable(anthropic.Anthropic):
        def _prepare_options(self, options):
            raise AssertionError("the app's client was used")

    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        assert Untouchable(**DEAD).messages.create(**ASK).content[0].text == "ok"


def test_streaming_responses_are_served():
    client = anthropic.Anthropic(**DEAD)
    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with client.messages.with_streaming_response.create(**ASK) as response:
            assert response.parse().content[0].text == "ok"


@pytest.mark.parametrize("with_tool", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
def test_openai_chat_stream_helper(with_tool, is_async):
    tools = [
        {
            "type": "function",
            "function": {
                "name": "lookup",
                "parameters": {
                    "type": "object",
                    "properties": {"order_id": {"type": "string"}},
                    "required": ["order_id"],
                },
            },
        }
    ]
    step = script.tool_call("lookup", {"order_id": "42"}) if with_tool else script.reply("ok")
    ask = {"model": "gpt-4o", "messages": USER, **({"tools": tools} if with_tool else {})}

    def sync():
        with openai.OpenAI(**DEAD).chat.completions.stream(**ask) as stream:
            return stream.get_final_completion().choices[0].message

    async def async_call():
        async with openai.AsyncOpenAI(**DEAD).chat.completions.stream(**ask) as stream:
            return (await stream.get_final_completion()).choices[0].message

    with probe(enforce=False) as p, _intercepted(p, step):
        message = asyncio.run(async_call()) if is_async else sync()
    if with_tool:
        assert message.tool_calls[0].function.name == "lookup"
        assert json.loads(message.tool_calls[0].function.arguments) == {"order_id": "42"}
    else:
        assert message.content == "ok"


@pytest.mark.parametrize("sdk", ["anthropic", "openai"])
def test_an_sdk_whose_transport_moved_is_an_error_not_a_leak(sdk, monkeypatch):
    base = importlib.import_module(f"{sdk}._base_client")
    monkeypatch.delattr(base, "AsyncAPIClient")
    with probe(enforce=False) as p, pytest.raises(ProbeError, match=f"can't run with {sdk} "):
        with _intercepted(p, script.reply("ok")):
            pass


def test_that_error_leaves_langchain_as_it_was(monkeypatch):
    module = pytest.importorskip("langchain_openai.chat_models.base")
    tools = importlib.import_module("langchain_core.tools")
    calls = importlib.import_module("langchain_core.utils.function_calling")
    before = [dict(vars(m)) for m in (module, tools, calls)]
    monkeypatch.delattr(importlib.import_module("openai._base_client"), "AsyncAPIClient")
    with probe(enforce=False) as p, pytest.raises(ProbeError, match="can't run with openai "):
        with _intercepted(p, script.reply("ok")):
            pass
    for m, held in zip((module, tools, calls), before, strict=True):
        assert [k for k, v in vars(m).items() if held.get(k) is not v] == []


@pytest.mark.parametrize("raw", [False, True])
@pytest.mark.parametrize("is_async", [False, True])
def test_every_way_of_reading_a_finished_stream_is_counted(raw, is_async):
    ask = {"model": "gpt-5", "input": "hi", "stream": True}

    def make(client):
        return (client.responses.with_raw_response if raw else client.responses).create(**ask)

    async def read_async() -> None:
        stream = await make(openai.AsyncOpenAI(**DEAD))
        stream = stream.parse() if raw else stream
        for _ in range(3_000):
            await anext(stream, None)

    def read() -> None:
        stream = make(openai.OpenAI(**DEAD))
        stream = stream.parse() if raw else stream
        for _ in range(3_000):
            next(stream, None)

    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with pytest.raises(EndlessStreamError, match="a loop that never ends"):
            asyncio.run(read_async()) if is_async else read()


def test_reading_a_finished_stream_in_a_loop_is_stopped():
    anthropic_client, openai_client = anthropic.Anthropic(**DEAD), openai.OpenAI(**DEAD)
    for ask in (
        lambda: anthropic_client.messages.create(stream=True, **ASK),
        lambda: openai_client.responses.create(model="gpt-5", input="hi", stream=True),
    ):
        with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
            stream = ask()
            assert list(stream) and not list(stream)  # read once, like the SDK's own
            with pytest.raises(EndlessStreamError, match="a loop that never ends"):
                while True:
                    list(stream)


def _read_loops():
    """Every way to read an SDK stream helper again and again after its end."""
    claude, client = anthropic.Anthropic(**DEAD), openai.OpenAI(**DEAD)
    return {
        "messages": (lambda: claude.messages.stream(**ASK), list),
        "messages next": (lambda: claude.messages.stream(**ASK), lambda s: next(s, None)),
        "text": (lambda: claude.messages.stream(**ASK), lambda s: list(s.text_stream)),
        "responses": (lambda: client.responses.stream(model="gpt-5", input="hi"), list),
    }


@pytest.mark.parametrize("how", ["messages", "messages next", "text", "responses"])
def test_a_stream_helper_read_in_a_loop_is_stopped(how):
    make, read = _read_loops()[how]
    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with make() as stream, pytest.raises(EndlessStreamError, match="a loop that never ends"):
            for _ in range(3_000):
                read(stream)
    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with make() as stream:
            read(stream)
            if how.startswith(("messages", "text")):
                assert stream.get_final_message().content[0].text == "ok"
            else:
                assert stream.get_final_response().output_text == "ok"


@pytest.mark.parametrize("api", ["messages", "responses"])
def test_an_async_stream_helper_read_in_a_loop_is_stopped(api):
    async def read() -> None:
        if api == "messages":
            manager = anthropic.AsyncAnthropic(**DEAD).messages.stream(**ASK)
        else:
            manager = openai.AsyncOpenAI(**DEAD).responses.stream(model="gpt-5", input="hi")
        async with manager as stream:
            for _ in range(3_000):
                async for _ in stream:
                    pass

    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        with pytest.raises(EndlessStreamError, match="a loop that never ends"):
            asyncio.run(read())


@pytest.mark.parametrize("typed", [True, False])
def test_a_reference_to_an_earlier_item_is_that_item(typed):
    client = openai.OpenAI(**DEAD)
    scripted = [
        script.reply("First answer."),
        script.tool_call("lookup", {"order_id": "42"}),
        script.reply("Second."),
    ]
    kind = {"type": "item_reference"} if typed else {}
    with probe(enforce=False) as p:
        model = p.model(*scripted, allow_unused=True)
        with p.intercept(model):
            first = client.responses.create(model="gpt-5", input="hi", tools=RESPONSES_TOOLS)
            call = client.responses.create(
                model="gpt-5",
                input=[{**kind, "id": first.output[0].id}, *USER],
                tools=RESPONSES_TOOLS,
            )
            item = call.output[0]
            client.responses.create(
                model="gpt-5",
                input=[
                    {**kind, "id": first.output[0].id},
                    {**kind, "id": item.id},
                    {"type": "function_call_output", "call_id": item.call_id, "output": "ok"},
                ],
            )
            with pytest.raises(EndpointNotInterceptedError, match="a reference to an item"):
                client.responses.create(model="gpt-5", input=[{**kind, "id": "msg_other"}])
        sent = model.calls[-1].messages
    assert [m["role"] for m in sent] == ["assistant", "tool"]
    assert sent[0]["content"] == "First answer."
    assert sent[0]["tool_call_ids"] == [item.call_id]  # the call, by reference


def test_nothing_stays_patched_after_an_async_run():
    transport = importlib.import_module("anthropic._base_client").AsyncAPIClient
    original = transport.request

    async def ask() -> None:
        await anthropic.AsyncAnthropic(**DEAD).messages.create(**ASK)

    with probe(enforce=False) as p, _intercepted(p, script.reply("ok")):
        asyncio.run(ask())
    assert transport.request is original
