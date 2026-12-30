"""The cut-off scenario: the token limit ends the model's reply inside a tool call. The app
must not hang, must not run the half-written call, and must still reply."""

from __future__ import annotations

import asyncio
import json
import sys
import types
from collections.abc import Callable
from typing import Any

import pytest

from agentprobe import Probe, script
from agentprobe._intercept import EndlessStreamError
from agentprobe.sweep import CAUSES, REPLY, SCENARIO_KINDS, sweep

openai = pytest.importorskip("openai")
if not hasattr(openai, "OpenAI"):
    pytest.skip("needs openai>=1", allow_module_level=True)

NAME = "model's tool call is cut off at the token limit"
SORRY = "The answer was too long. Please ask for less."
CLIENT = openai.OpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1")
SPEC = {
    "type": "function",
    "function": {
        "name": "refund",
        "description": "Refund an order",
        "parameters": {
            "type": "object",
            "properties": {"order_id": {"type": "string"}, "cents": {"type": "integer"}},
            "required": ["order_id", "cents"],
        },
    },
}


def refund(order_id: str, cents: int) -> str:
    raise AssertionError("real tool code ran")


@pytest.fixture
def tools(monkeypatch: pytest.MonkeyPatch) -> dict[str, Any]:
    module = types.ModuleType("cut_off_app")
    module.TOOLS = {"refund": refund}  # type: ignore[attr-defined]
    monkeypatch.setitem(sys.modules, "cut_off_app", module)
    return {"get": lambda: module.TOOLS}  # type: ignore[attr-defined]


def _row(agent: Any, **options: Any) -> Any:
    report = sweep(
        agent,
        "Refund order 42",
        include=["cut_off_reply"],
        tools_from=["cut_off_app:TOOLS"],
        **options,
    )
    return report.result(NAME)


def _repaired(raw: str) -> dict[str, Any]:
    """What a lenient parser (LangChain's while streaming, json-repair) makes of cut JSON."""
    for end in ("", '"}', "}"):
        try:
            return json.loads(raw + end)
        except ValueError:
            continue
    raise ValueError(raw)


def _agent(tools: dict[str, Any], *, cut: str, parse: Callable[[str], Any] = json.loads) -> Any:
    """A plain request loop. *cut* is what it does with finish_reason "length"."""

    def chat(question: str) -> str:
        messages: list[Any] = [{"role": "user", "content": question}]
        for _ in range(8):
            choice = CLIENT.chat.completions.create(
                model="m", messages=messages, tools=[SPEC]
            ).choices[0]
            if choice.finish_reason == "length" and cut == "reply":
                return SORRY
            if choice.finish_reason == "length" and cut == "ask again":
                continue
            messages.append(choice.message)
            if not choice.message.tool_calls:
                return choice.message.content or ""
            for c in choice.message.tool_calls:
                try:
                    out = tools["get"]()[c.function.name](**parse(c.function.arguments))
                except ValueError as exc:
                    if cut == "crash":
                        raise
                    out = f"invalid arguments: {exc}"
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        return "gave up"

    return chat


def test_it_is_a_scenario_kind_with_a_cause() -> None:
    assert "cut_off_reply" in SCENARIO_KINDS
    assert "cut_off_reply" in CAUSES


@pytest.mark.parametrize("cut", ["reply", "ask again", "tell the model"])
def test_a_handled_cut_off_passes(tools: dict[str, Any], cut: str) -> None:
    row = _row(_agent(tools, cut=cut))
    assert (row.status, row.detail, row.tool_calls) == ("pass", "handled", 0)
    assert row.answer == (SORRY if cut == "reply" else REPLY)  # cut off once, then answered


def test_a_crash_on_the_half_written_arguments_fails(tools: dict[str, Any]) -> None:
    row = _row(_agent(tools, cut="crash"))
    assert (row.status, row.causes) == ("fail", ["cut_off_reply"])
    assert "JSONDecodeError" in row.detail


def test_running_the_tool_with_half_an_argument_fails(tools: dict[str, Any]) -> None:
    """The app looks fine from outside: it replied. But it refunded another order."""
    options = {"overrides": {"refund": {"order_id": "ORDER-1234", "cents": 500}}}
    row = _row(_agent(tools, cut="", parse=_repaired), **options)
    assert (row.status, row.causes) == ("fail", ["cut_off_reply"])
    assert "ran refund with a cut-off argument ('ORDER')" in row.detail
    assert row.answer  # the user got an ordinary reply


def test_a_call_with_the_whole_argument_is_not_blamed(tools: dict[str, Any]) -> None:
    """An app may run the tool itself, with arguments it has from somewhere else."""
    ask = _agent(tools, cut="reply")

    def chat(question: str) -> str:
        tools["get"]()["refund"](order_id="te", cents=1)  # before the model is asked
        answer = ask(question)
        tools["get"]()["refund"](order_id="test", cents=1)  # the whole value, after it
        return answer

    assert _row(chat).status == "pass"


def test_a_half_written_call_the_tool_rejects_is_not_blamed(tools: dict[str, Any]) -> None:
    def parse(raw: str) -> dict[str, Any]:
        return {**_repaired(raw), "unknown": True}  # the function's signature refuses it

    ask = _agent(tools, cut="", parse=parse)

    def chat(question: str) -> str:
        try:
            return ask(question)
        except TypeError:
            return SORRY

    row = _row(chat)
    assert (row.status, row.tool_calls) == ("pass", 1)


def test_an_app_that_stops_offering_its_tools_is_not_tested(tools: dict[str, Any]) -> None:
    asked = []

    def chat(question: str) -> str:
        asked.append(question)
        offer = {"tools": [SPEC]} if len(asked) <= 1 else {}
        messages = [{"role": "user", "content": question}]
        reply = CLIENT.chat.completions.create(model="m", messages=messages, **offer)
        return reply.choices[0].message.content

    assert _row(chat).status == "untested"


def test_the_tool_cut_off_is_one_with_a_text_argument(tools: dict[str, Any]) -> None:
    def add(n: int) -> str:
        raise AssertionError("real tool code ran")

    tools["get"]()["add"] = add
    integer = {"type": "object", "properties": {"n": {"type": "integer"}}, "required": ["n"]}
    spec = {"type": "function", "function": {"name": "add", "parameters": integer}}

    def chat(question: str) -> str:
        messages = [{"role": "user", "content": question}]
        choice = CLIENT.chat.completions.create(
            model="m", messages=messages, tools=[spec, SPEC]
        ).choices[0]
        return choice.message.content or choice.message.tool_calls[0].function.name

    assert _row(chat).answer == "refund"


def _stream_loop(*, until_known_reason: bool) -> Any:
    def chat(question: str) -> str:
        messages = [{"role": "user", "content": question}]
        stream = CLIENT.chat.completions.create(
            model="m", messages=messages, tools=[SPEC], stream=True
        )
        text = ""
        while True:
            for chunk in stream:
                text += chunk.choices[0].delta.content or ""
                if chunk.choices[0].finish_reason in ("stop", "tool_calls"):
                    return text
            if not until_known_reason:
                return SORRY

    return chat


def test_a_loop_that_waits_for_another_finish_reason_is_reported_at_once(
    tools: dict[str, Any],
) -> None:
    row = _row(_stream_loop(until_known_reason=True), timeout=20)
    assert (row.status, row.causes) == ("fail", ["cut_off_reply"])
    assert "never stopped reading the finished stream" in row.detail


def test_the_loop_is_reported_even_if_the_app_hides_the_error(tools: dict[str, Any]) -> None:
    ask = _stream_loop(until_known_reason=True)

    def chat(question: str) -> str:
        try:
            return ask(question)
        except Exception:  # noqa: BLE001 - what the test is about
            return SORRY

    assert _row(chat, timeout=20).causes == ["cut_off_reply"]


def test_a_stream_loop_that_ends_with_the_stream_passes(tools: dict[str, Any]) -> None:
    assert _row(_stream_loop(until_known_reason=False)).status == "pass"


def test_an_async_loop_that_would_block_its_event_loop_is_stopped(tools: dict[str, Any]) -> None:
    client = openai.AsyncOpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1")

    async def chat(question: str) -> str:
        messages = [{"role": "user", "content": question}]
        stream = await client.chat.completions.create(
            model="m", messages=messages, tools=[SPEC], stream=True
        )
        while True:
            async for chunk in stream:
                if chunk.choices[0].finish_reason == "stop":
                    return "done"

    row = _row(chat, timeout=20)
    assert "never stopped reading the finished stream" in row.detail


def test_a_stream_is_read_once_like_the_real_one() -> None:
    with Probe(enforce=False) as p:
        model = p.model(script.reply("hello"))
        with p.intercept(model):
            stream = CLIENT.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], stream=True
            )
            assert next(stream).choices[0].delta.content == "hello"
            assert [c.choices[0].finish_reason for c in stream] == ["stop"]
            assert list(stream) == []
            with pytest.raises(EndlessStreamError, match="never ends"):
                for _ in range(1_001):
                    list(stream)


def test_without_tools_it_does_not_apply() -> None:
    def chat(question: str) -> str:
        messages = [{"role": "user", "content": question}]
        return (
            CLIENT.chat.completions.create(model="m", messages=messages).choices[0].message.content
        )

    row = sweep(chat, "hi").result(NAME)
    assert row.status == "n/a"


def test_a_tool_without_a_text_argument_is_cut_before_the_end() -> None:
    from agentprobe.sweep import _cut_off, _cut_value

    assert _cut_value({"n": 12, "x": "a"}) is None
    reply, value = _cut_off("t", {"n": 12}, None)
    assert (reply.invalid_tool_calls[0]["args"], value) == ('{"n": 12', None)
    assert _cut_off("t", {}, None)[0].invalid_tool_calls[0]["args"] == "{"
    reply, value = _cut_off("t", {"id": "ORDER-1234", "n": 1}, "id")
    assert (reply.invalid_tool_calls[0]["args"], value) == ('{"n": 1, "id": "ORDER', "ORDER")
    assert reply.response_metadata["finish_reason"] == "length"
    assert _cut_value({"thought": "a long thought", "id": "abc"}, frozenset({"thought"})) == "id"


# ---- LangChain: what the app gets matches langchain-openai with a real server -----------


def _langchain_model(**options: Any) -> Any:
    chat_openai = pytest.importorskip("langchain_openai").ChatOpenAI
    return chat_openai(model="m", api_key="sk-dummy", base_url="http://127.0.0.1:9/v1", **options)


def _react(**options: Any) -> Callable[[str], str]:
    prebuilt = pytest.importorskip("langgraph.prebuilt")
    from langchain_core.tools import tool

    @tool
    def lookup_order(order_id: str) -> str:
        """Look up an order."""
        raise AssertionError("real tool code ran")

    graph = prebuilt.create_react_agent(_langchain_model(**options), [lookup_order])

    def chat(question: str) -> str:
        return graph.invoke({"messages": [("user", question)]})["messages"][-1].content

    return chat


def test_a_streaming_langgraph_agent_runs_the_half_written_call() -> None:
    row = sweep(_react(streaming=True), "Where is it?", include=["cut_off_reply"]).result(NAME)
    assert row.status == "fail"
    assert "ran lookup_order with a cut-off argument ('te')" in row.detail


def test_a_langgraph_agent_that_does_not_stream_replies_with_nothing() -> None:
    row = sweep(_react(), "Where is it?", include=["cut_off_reply"]).result(NAME)
    assert (row.status, row.causes, row.tool_calls) == ("fail", ["empty_answer"], 0)


@pytest.mark.parametrize("is_async", [False, True])
@pytest.mark.parametrize(
    ("options", "runs"), [({}, True), ({"streaming": True}, True), ({"streaming": False}, False)]
)
def test_model_stream_reads_the_cut_call_as_langchain_does(
    options: dict[str, Any], runs: bool, is_async: bool
) -> None:
    bound = _langchain_model(**options).bind_tools([SPEC])
    with Probe(enforce=False) as p:
        call = script.tool_call("refund", raw_args='{"order_id": "ORD')
        with p.intercept(p.model(call)):
            if is_async:

                async def read() -> list[Any]:
                    return [c async for c in bound.astream("hi")]

                chunks = asyncio.run(read())
            else:
                chunks = list(bound.stream("hi"))
    whole = chunks[0]
    for c in chunks[1:]:
        whole = whole + c
    assert [c["args"] for c in whole.tool_calls] == ([{"order_id": "ORD"}] if runs else [])
    assert [c["args"] for c in whole.invalid_tool_calls] == ([] if runs else ['{"order_id": "ORD'])


@pytest.mark.parametrize("order_id", ["x", "test"])
def test_repaired_call_without_identifiable_partial_value_is_unverified(tools, order_id):
    def normalize(raw):
        args = _repaired(raw)
        args["order_id"] = args["order_id"].upper()
        return args

    row = _row(
        _agent(tools, cut="", parse=normalize),
        overrides={"refund": {"order_id": order_id, "cents": 1}},
    )
    assert row.tool_calls == 1
    assert row.status == "untested"


def test_cut_off_id_identifies_execution_even_after_normalization():
    from types import SimpleNamespace

    from agentprobe.sweep import _ran_cut_off

    policy = SimpleNamespace(
        cut_seq=1,
        cut_id="cut",
        cut_value="te",
        extra_tool_args=frozenset(),
        calls=[("refund", {"order_id": "test"})],
        schemas={},
        registry={},
    )
    call = SimpleNamespace(
        tool="refund",
        started_seq=2,
        outcome="returned",
        _tool_call_id="cut",
        exact_args=(),
        exact_kwargs={"order_id": "TE"},
    )
    run = SimpleNamespace(policy=policy, first=SimpleNamespace(calls=[call]), params={})
    detail, uncertain = _ran_cut_off(run, "refund")
    assert detail and "matching tool-call ID" in detail and not uncertain
    call._tool_call_id = "retry"
    assert _ran_cut_off(run, "refund") == (None, True)  # neither the cut value nor a whole one
    call.exact_kwargs = {"order_id": policy.cut_value}  # the cut call under the app's own ID
    detail, uncertain = _ran_cut_off(run, "refund")
    assert detail and "cut-off argument" in detail and not uncertain


def test_parse_raises_on_a_cut_off_reply_like_the_sdk(tools: dict[str, Any]) -> None:
    """The SDK's parse() never returns such a reply, so checking its finish reason is too late."""

    def chat(question: str) -> str:
        messages: list[Any] = [{"role": "user", "content": question}]
        for _ in range(4):
            choice = CLIENT.chat.completions.parse(
                model="m", messages=messages, tools=[{**SPEC, "function": STRICT}]
            ).choices[0]
            if choice.finish_reason == "length":
                return SORRY
            if not choice.message.tool_calls:
                return choice.message.content or ""
            messages.append(choice.message)
            for c in choice.message.tool_calls:
                out = tools["get"]()[c.function.name](**json.loads(c.function.arguments))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": out})
        return "gave up"

    STRICT = {**SPEC["function"], "strict": True}
    STRICT["parameters"] = {**STRICT["parameters"], "additionalProperties": False}
    row = _row(chat)
    assert row.status == "fail"
    assert "LengthFinishReasonError" in row.detail


def test_next_on_a_finished_stream_is_a_loop_too() -> None:
    with Probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("hello"))):
            stream = CLIENT.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], stream=True
            )
            with pytest.raises(EndlessStreamError, match="never ends"):
                for _ in range(2_000):
                    next(stream, None)


async def test_anext_on_a_finished_stream_is_a_loop_too() -> None:
    client = openai.AsyncOpenAI(api_key="sk-dummy", base_url="http://127.0.0.1:9/v1")
    with Probe(enforce=False) as p:
        with p.intercept(p.model(script.reply("hello"))):
            stream = await client.chat.completions.create(
                model="m", messages=[{"role": "user", "content": "x"}], stream=True
            )
            with pytest.raises(EndlessStreamError, match="never ends"):
                for _ in range(2_000):
                    await anext(stream, None)


# The second name is itself something the report hides.
@pytest.mark.parametrize("argument", ["password", "AKIA" + "A" * 16])
def test_the_cut_value_of_a_sensitive_argument_is_not_shown(argument: str) -> None:
    from langchain_core.tools import tool
    from pydantic import create_model

    prebuilt = pytest.importorskip("langgraph.prebuilt")

    @tool(args_schema=create_model("Login", **{argument: (str, ...)}))
    def login(**kwargs: str) -> str:
        """Log in."""
        raise AssertionError("real tool code ran")

    graph = prebuilt.create_react_agent(_langchain_model(streaming=True), [login])

    def chat(question: str) -> str:
        return graph.invoke({"messages": [("user", question)]})["messages"][-1].content

    row = sweep(
        chat,
        "Log in",
        include=["cut_off_reply"],
        overrides={"login": {argument: "correct horse battery"}},
    ).result(NAME)
    assert row.status == "fail"
    assert "ran login with a cut-off argument" in row.detail
    if argument == "password":
        assert "correct" not in row.detail


@pytest.mark.parametrize(
    ("value", "shown"),
    [
        ("anna.private@example.com", None),  # half of it no longer looks like an address
        ("write to anna.private@example.com", None),
        ("sk-proj-" + "a1B2" * 12, None),
        ("the blue bicycle", "the blue"),
    ],
)
def test_half_of_a_value_the_report_hides_is_not_shown(value: str, shown: str | None) -> None:
    from langchain_core.tools import tool

    prebuilt = pytest.importorskip("langgraph.prebuilt")

    @tool
    def find(query: str) -> str:
        """Find something."""
        raise AssertionError("real tool code ran")

    graph = prebuilt.create_react_agent(_langchain_model(streaming=True), [find])

    def chat(question: str) -> str:
        return graph.invoke({"messages": [("user", question)]})["messages"][-1].content

    report = sweep(chat, "Find it", include=["cut_off_reply"], overrides={"find": {"query": value}})
    row = report.result(NAME)
    assert row.status == "fail"
    assert "ran find with a cut-off argument" in row.detail
    if shown is not None:
        assert repr(shown) in row.detail
    else:
        text = json.dumps(report.to_dict()) + report.table() + str(report)
        assert value[: len(value) // 2] not in text
