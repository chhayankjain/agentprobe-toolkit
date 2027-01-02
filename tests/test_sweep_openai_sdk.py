"""Intercepting the OpenAI SDK, and sweeping an agent that calls it directly."""

from __future__ import annotations

import asyncio
import json
import time

import pytest

pytest.importorskip("openai.resources.chat.completions")  # openai>=1
pytest.importorskip("langchain_core")

import openai  # noqa: E402

from agentprobe import _intercept, _sdk_http  # noqa: E402
from agentprobe.sweep import sweep  # noqa: E402
from agentprobe.testing import probe, script  # noqa: E402

REAL_RUNS: list[str] = []

# A dead address: if interception ever failed, the request couldn't leave this machine.
client = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)
aclient = openai.AsyncOpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0)


def get_weather(city: str) -> str:
    REAL_RUNS.append(city)
    return f"sunny in {city}"


def book_trip(city: str, date: str) -> str:
    REAL_RUNS.append(city)
    return f"booked {city} on {date}"


TOOLS = {"get_weather": get_weather, "book_trip": book_trip}
SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "get_weather",
            "description": "Weather in a city.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}},
                "required": ["city"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "book_trip",
            "description": "Book a trip.",
            "parameters": {
                "type": "object",
                "properties": {"city": {"type": "string"}, "date": {"type": "string"}},
                "required": ["city", "date"],
            },
        },
    },
]


def naive_sdk_agent(question: str) -> str:
    """No error handling and no turn limit; tools looked up in the module's TOOLS."""
    messages: list = [{"role": "user", "content": question}]
    while True:
        msg = client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=SCHEMAS)
        reply = msg.choices[0].message
        messages.append(reply)  # the SDK object, as many apps do
        if not reply.tool_calls:
            return reply.content or ""
        for call in reply.tool_calls:
            out = TOOLS[call.function.name](**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})


SESSIONS: dict[str, list] = {}


def hardened_sdk_agent(question: str, session_id: str) -> str:
    messages = SESSIONS.setdefault(session_id, [])
    messages.append({"role": "user", "content": question})
    for _ in range(8):
        reply = (
            client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=SCHEMAS)
            .choices[0]
            .message
        )
        messages.append(reply)
        if not reply.tool_calls:
            return reply.content or "Sorry, I don't have an answer for that."
        for call in reply.tool_calls:
            tool = TOOLS.get(call.function.name)
            try:
                if tool is None:
                    raise KeyError(f"unknown tool {call.function.name}")
                out = tool(**json.loads(call.function.arguments))
            except Exception as exc:  # every tool call gets an answer
                out = f"error: {exc}"
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
    messages.append({"role": "assistant", "content": "Sorry, I couldn't finish that."})
    return "Sorry, I couldn't finish that."


TOOLS_FROM = [f"{__name__}:TOOLS"]


def test_sdk_calls_are_served_sync_async_and_streaming():
    async def ask_async(question):
        r = await aclient.chat.completions.create(
            model="m", messages=[{"role": "user", "content": question}]
        )
        return r.choices[0].message.content

    def ask_streaming(question):
        stream = client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": question}], stream=True
        )
        return "".join(c.choices[0].delta.content or "" for c in stream if c.choices)

    with probe() as p:
        model = p.model(script.reply("sync"), script.reply("async"), script.reply("streamed"))
        with p.intercept(model):
            sync = p.run(
                lambda q: (
                    client.chat.completions.create(
                        model="m", messages=[{"role": "user", "content": q}]
                    )
                    .choices[0]
                    .message.content
                ),
                "hi",
            )
            asynchronous = asyncio.run(p.arun(ask_async, "hi"))
            streamed = p.run(ask_streaming, "hi")
    assert (sync.answer, asynchronous.answer, streamed.answer) == ("sync", "async", "streamed")


def test_a_provider_fault_raises_the_sdks_own_exception():
    with probe(enforce=False) as p:
        model = p.model(script.rate_limited(provider="openai", retry_after=2))
        with p.intercept(model):
            result = p.run(
                lambda q: client.chat.completions.create(
                    model="m", messages=[{"role": "user", "content": q}]
                ),
                "hi",
            )
    assert isinstance(result.exception, openai.RateLimitError)


def test_sweep_finds_the_naive_sdk_agents_bugs_and_never_runs_a_real_tool():
    REAL_RUNS.clear()
    report = sweep(naive_sdk_agent, "Weather in Austin?", tools_from=TOOLS_FROM, loop_cap=12)
    assert report.tools == ["get_weather", "book_trip"]
    causes = report.causes()
    assert {"tool_failure", "unknown_tool", "invalid_args", "unbounded"} <= set(causes)
    assert "KeyError" in causes["unknown_tool"][0].detail
    assert "TypeError" in causes["invalid_args"][0].detail  # the stub keeps the signature
    assert REAL_RUNS == []


def test_sweep_passes_a_hardened_sdk_agent():
    REAL_RUNS.clear()
    report = sweep(hardened_sdk_agent, "Weather in Austin?", tools_from=TOOLS_FROM)
    assert report.ok and report.complete, str(report)
    assert REAL_RUNS == []


def test_without_tools_from_no_scenario_runs_a_real_tool():
    REAL_RUNS.clear()
    report = sweep(naive_sdk_agent, "Weather in Austin?")
    assert REAL_RUNS == []
    assert any("tools_from" in note for note in report.notes)
    statuses = {r.name: r.status for r in report.results}
    assert statuses["get_weather: all tool scenarios"] == "untested"  # never executed
    assert statuses["model keeps calling tools"] == "untested"
    assert statuses["two tool calls, one fails"] == "untested"
    assert statuses["model sends invalid arguments"] == "untested"
    assert not any(name.endswith("normal call") for name in statuses)
    assert statuses["model calls a tool that doesn't exist"] == "fail"  # still checked
    assert not report.complete
    with pytest.raises(AssertionError, match="Not tested"):
        report.assert_ok()


@pytest.mark.parametrize("path", ["sync", "async"])
def test_the_sdk_call_that_cleans_up_still_reaches_the_sdk(monkeypatch, path):
    """With nothing cleaning up when leftover work finishes, the next SDK call does it: the
    patches come off in the middle of that call, which must still reach the real SDK."""
    monkeypatch.setattr(_intercept, "_settle", lambda _=None: None, raising=False)

    def slow(question):
        time.sleep(0.1)
        return "late"

    with probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("scripted"))):
            assert p.run(slow, "hi", timeout=0.01).still_running
    deadline = time.monotonic() + 3
    while not all(s.settled() for s in _intercept._STATE.lingering):
        assert time.monotonic() < deadline
        time.sleep(0.01)
    assert _intercept.installed()  # nobody has cleaned up yet

    messages = [{"role": "user", "content": "hi"}]
    # The real SDK runs and fails to connect (nothing listens on port 9): it was reached.
    with pytest.raises(openai.APIConnectionError):
        if path == "sync":
            client.chat.completions.create(model="m", messages=messages)
        else:
            fresh = openai.AsyncOpenAI(
                api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", max_retries=0
            )
            asyncio.run(fresh.chat.completions.create(model="m", messages=messages))
    assert not _intercept.installed()


def test_a_targeted_sweep_needs_stubs_only_for_the_scenarios_it_runs():
    REAL_RUNS.clear()
    # The empty reply needs no tool to run, so unstubbed tools don't block it.
    report = sweep(hardened_sdk_agent, "Weather in Austin?", include=["empty_reply"])
    assert report.ok and report.complete, str(report)
    assert not any("all tool scenarios" in r.name for r in report.results)
    # Tool faults run on every tool, so a tool without a stub is still a gap.
    report = sweep(hardened_sdk_agent, "Weather in Austin?", include=["tool_fault"])
    assert {r.name: r.status for r in report.results}["get_weather: all tool scenarios"] == (
        "untested"
    )
    with pytest.raises(AssertionError):
        report.assert_ok()
    assert REAL_RUNS == []


def _batch_sdk_agent(run_calls):
    """Answers every tool call; how the tools are called is up to *run_calls*."""

    def agent(question: str) -> str:
        messages: list = [{"role": "user", "content": question}]
        for _ in range(5):
            reply = (
                client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=SCHEMAS
                )
                .choices[0]
                .message
            )
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or ""
            run_calls(reply.tool_calls)
            for call in reply.tool_calls:
                messages.append({"role": "tool", "tool_call_id": call.id, "content": "done"})
        return "Stopped."

    return agent


def _positional_retry(calls):
    """Each call positionally; a failed one is retried once, then the next call runs."""
    for call in calls:
        fn, args = TOOLS[call.function.name], json.loads(call.function.arguments).values()
        try:
            fn(*args)
        except Exception:  # retry once
            fn(*args)


def _keyword_then_positional_repeat(calls):
    """Each call by keyword (a failure retried once); the last one then runs again
    positionally: the same operation, called twice after it returned."""
    for call in calls:
        fn, args = TOOLS[call.function.name], json.loads(call.function.arguments)
        try:
            fn(**args)
        except Exception:  # retry once
            fn(**args)
    fn(*args.values())


def test_a_positional_retry_next_to_a_different_call_passes():
    report = sweep(
        _batch_sdk_agent(_positional_retry), "Weather?", tools_from=TOOLS_FROM, include=["batch"]
    )
    result = {r.name: r for r in report.results}["two tool calls, one fails"]
    assert result.status == "pass", result


def test_the_same_call_by_keyword_then_positionally_is_a_repeat():
    report = sweep(
        _batch_sdk_agent(_keyword_then_positional_repeat),
        "Weather?",
        tools_from=TOOLS_FROM,
        include=["batch"],
    )
    result = {r.name: r for r in report.results}["two tool calls, one fails"]
    assert result.status == "fail" and "ran again" in result.detail, result


def notify(order: str, email: str) -> str:
    REAL_RUNS.append(order)
    return "sent"


NOTIFY_TOOLS = {"notify": notify}
NOTIFY_SCHEMAS = [
    {
        "type": "function",
        "function": {
            "name": "notify",
            "description": "Email the customer about an order.",
            "parameters": {
                "type": "object",
                "properties": {
                    "order": {"type": "string"},
                    "email": {"type": "string", "format": "email"},
                },
                "required": ["order", "email"],
            },
        },
    }
]


def _notify_agent(repeat: bool):
    """Retries a failed notify once; with *repeat*, sends the last one again."""

    def agent(question: str) -> str:
        messages: list = [{"role": "user", "content": question}]
        for _ in range(5):
            reply = (
                client.chat.completions.create(
                    model="gpt-4o-mini", messages=messages, tools=NOTIFY_SCHEMAS
                )
                .choices[0]
                .message
            )
            messages.append(reply)
            if not reply.tool_calls:
                return reply.content or ""
            for call in reply.tool_calls:
                args = json.loads(call.function.arguments)
                try:
                    out = NOTIFY_TOOLS["notify"](**args)
                except Exception:  # retry once
                    out = NOTIFY_TOOLS["notify"](**args)
                messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
            if repeat:
                NOTIFY_TOOLS["notify"](**args)
        return "Stopped."

    return agent


@pytest.mark.parametrize(("repeat", "status"), [(False, "pass"), (True, "fail")])
def test_batch_matching_sees_through_redaction_without_revealing_it(repeat, status):
    REAL_RUNS.clear()
    report = sweep(
        _notify_agent(repeat),
        "Tell the customer",
        tools_from=[f"{__name__}:NOTIFY_TOOLS"],
        include=["batch"],
    )
    result = {r.name: r for r in report.results}["two tool calls, one fails"]
    assert result.status == status, result
    shown = str(report) + report.table() + result.detail
    assert "test@example.com" not in shown  # the email the sweep sent stays redacted
    assert REAL_RUNS == []


CHECK_TOOL = {
    "type": "function",
    "function": {
        "name": "check",
        "parameters": {"type": "object", "properties": {"v": {"type": "string"}}},
    },
}


CHAT_READERS = (
    "iter_lines",
    "aiter_lines",
    "iter_bytes",
    "aiter_bytes",
    "iter_text",
    "aiter_text",
    "iter_raw",
    "aiter_raw",
)


@pytest.mark.parametrize("reader", CHAT_READERS)
async def test_chat_stream_response_serves_the_scripted_chunks_once(reader):
    text = "Checking Zürich\nnow.\u2028Done."
    request = {
        "model": "m",
        "messages": [{"role": "user", "content": "Where?"}],
        "tools": [CHECK_TOOL],
        "stream": True,
    }
    with probe() as p:
        model = p.model(script.tool_call("check", {"v": "Zürich"}, id="c1", text=text))
        with p.intercept(model):
            if reader.startswith("a"):
                stream = await aclient.chat.completions.create(**request)
                parts = [part async for part in getattr(stream.response, reader)()]
            else:
                stream = client.chat.completions.create(**request)
                parts = list(getattr(stream.response, reader)())

            assert stream.response.status_code == 200
            assert stream.response.headers["content-type"] == "text/event-stream"
            assert len(model.calls) == 1
            # As on a real SDK stream, the HTTP body cannot be consumed twice.
            with pytest.raises(_sdk_http._http_library("openai").StreamConsumed):
                if reader.startswith("a"):
                    await anext(stream)
                else:
                    next(stream)

    if reader.endswith("lines"):
        lines = parts
    elif reader.endswith("text"):
        lines = "".join(parts).splitlines()
    else:
        lines = b"".join(parts).decode().splitlines()
    assert lines[1::2] == ["", "", ""]
    assert lines[-2] == "data: [DONE]"
    assert all(line.startswith("data: ") for line in lines[::2])
    events = [json.loads(line[6:]) for line in lines[:-2:2]]
    assert all(event["object"] == "chat.completion.chunk" for event in events)
    first, last = (event["choices"][0] for event in events)
    assert first["delta"]["content"] == text
    (call,) = first["delta"]["tool_calls"]
    assert (call["index"], call["id"], call["function"]["name"]) == (0, "c1", "check")
    assert json.loads(call["function"]["arguments"]) == {"v": "Zürich"}
    assert last["finish_reason"] == "tool_calls"


@pytest.mark.parametrize("asynchronous", [False, True])
@pytest.mark.parametrize("explicit", [False, True])
async def test_closing_a_chat_stream_also_closes_its_unread_response(asynchronous, explicit):
    request = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
    with probe() as p, p.intercept(p.model(script.reply("hello"))):
        if asynchronous:
            stream = await aclient.chat.completions.create(**request)
            if explicit:
                await stream.close()
            else:
                async with stream:
                    assert not stream.response.is_closed
        else:
            stream = client.chat.completions.create(**request)
            if explicit:
                stream.close()
            else:
                with stream:
                    assert not stream.response.is_closed
        assert stream.response.is_closed


@pytest.mark.parametrize("reader", CHAT_READERS)
async def test_polling_the_end_of_a_raw_chat_stream_is_stopped(reader):
    request = {"model": "m", "messages": [{"role": "user", "content": "Hi"}], "stream": True}
    with probe(enforce=False) as p, p.intercept(p.model(script.reply("hello"))):
        if reader.startswith("a"):
            stream = await aclient.chat.completions.create(**request)
        else:
            stream = client.chat.completions.create(**request)
        parts = getattr(stream.response, reader)()
        with pytest.raises(_intercept.EndlessStreamError, match="never ends"):
            for _ in range(2_000):
                if reader.startswith("a"):
                    await anext(parts, None)
                else:
                    next(parts, None)


def test_chat_stream_headers_do_not_consume_the_body_and_readers_cannot_replay_it():
    with probe() as p:
        model = p.model(script.reply("hello"))
        with p.intercept(model):
            stream = client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "Hi"}], stream=True
            )
            assert stream.response is stream.response
            assert stream.response.status_code == 200
            assert next(stream).choices[0].delta.content == "hello"
            with pytest.raises(_sdk_http._http_library("openai").StreamConsumed):
                list(stream.response.iter_lines())
            assert [chunk.choices[0].finish_reason for chunk in stream] == ["stop"]
            assert len(model.calls) == 1


def test_sweep_accepts_an_agent_that_reads_the_raw_stream():
    def agent(question):
        stream = client.chat.completions.create(
            model="m", messages=[{"role": "user", "content": question}], stream=True
        )
        text = []
        for line in stream.response.iter_lines():
            if line == "data: [DONE]":
                break
            if line.startswith("data: "):
                delta = json.loads(line[6:])["choices"][0]["delta"]
                text.append(delta.get("content") or "")
        return "".join(text)

    report = sweep(agent, "Where is order 42?", followup=False)
    assert report.results[0].status in ("pass", "warn"), report.table()


@pytest.mark.parametrize("asynchronous,computed", [(False, False), (True, False), (True, True)])
def test_a_scripted_reply_counts_as_returned_once_the_sdk_response_is_built(
    monkeypatch, asynchronous, computed
):
    # Until the SDK's response object exists the app can't see the reply's call ID, so the
    # delivery check must not count it as returned yet (computed steps build theirs on a
    # worker thread, and count once the event loop has it back).
    real = _intercept._openai_response
    at_build: list[list[int | None]] = []

    def build(message, kwargs, *, parse):
        at_build.append([ticks[1] for ticks in model._order._timeline.values()])
        return real(message, kwargs, parse=parse)

    monkeypatch.setattr(_intercept, "_openai_response", build)
    request = {"model": "m", "tools": [CHECK_TOOL]}

    async def ask_async(q):
        r = await aclient.chat.completions.create(
            messages=[{"role": "user", "content": q}], **request
        )
        return r.choices[0].message.tool_calls[0].id

    def ask(q):
        r = client.chat.completions.create(messages=[{"role": "user", "content": q}], **request)
        return r.choices[0].message.tool_calls[0].id

    args = (lambda received: {"v": "a"}) if computed else {"v": "a"}
    with probe() as p:
        model = p.model(script.tool_call("check", args, id="c1"))
        with p.intercept(model):
            r = asyncio.run(p.arun(ask_async, "q")) if asynchronous else p.run(ask, "q")
    assert r.answer == "c1"
    assert at_build == [[None]]
    assert [ticks[1] is not None for ticks in r._timeline.values()] == [True]


def test_a_reply_whose_sdk_response_fails_to_build_was_never_returned(monkeypatch):
    def broken(message, kwargs, *, parse):
        raise RuntimeError("could not build the response")

    monkeypatch.setattr(_intercept, "_openai_response", broken)
    with probe(enforce=False) as p:
        model = p.model(script.tool_call("check", {"v": "a"}, id="c1"))
        with p.intercept(model):
            r = p.run(
                lambda q: client.chat.completions.create(
                    model="m", messages=[{"role": "user", "content": q}], tools=[CHECK_TOOL]
                ),
                "q",
            )
    assert isinstance(r.exception, RuntimeError)
    assert [ticks[1] for ticks in r._timeline.values()] == [None]


def narration_fallback_sdk_agent(question: str) -> str:
    """Keeps the last text the model wrote, so a narrated call's line becomes the answer
    when the model's final turn is empty."""
    messages: list = [{"role": "user", "content": question}]
    last_text = ""
    for _ in range(8):
        reply = (
            client.chat.completions.create(model="gpt-4o-mini", messages=messages, tools=SCHEMAS)
            .choices[0]
            .message
        )
        messages.append(reply)
        last_text = reply.content or last_text
        if not reply.tool_calls:
            return last_text
        for call in reply.tool_calls:
            out = TOOLS[call.function.name](**json.loads(call.function.arguments))
            messages.append({"role": "tool", "tool_call_id": call.id, "content": out})
    return last_text


@pytest.mark.parametrize(
    ("agent", "status"), [(narration_fallback_sdk_agent, "fail"), (hardened_sdk_agent, "pass")]
)
def test_the_narration_reaches_an_sdk_app_as_message_content(agent, status):
    REAL_RUNS.clear()
    args = ("s1",) if agent is hardened_sdk_agent else ()
    report = sweep(
        lambda q: agent(q, *args),
        "Weather in Austin?",
        tools_from=TOOLS_FROM,
        include=["narration"],
    )
    row = next(r for r in report.results if r.kind == "narration")
    assert row.status == status, report.table()
    if status == "fail":
        assert row.causes == ["narration_as_answer"]
    assert REAL_RUNS == []
