"""Streamed answers: shapes found in review (#285). Each is read as the user would see it,
or listed as unknown, never passed by accident."""

from __future__ import annotations

import asyncio
import json
import threading
from types import SimpleNamespace
from typing import Any

import pytest

from agentprobe import _stream
from agentprobe.testing import probe

langgraph = pytest.importorskip("langgraph")

from langchain_core.messages import AIMessage  # noqa: E402
from langgraph.graph import END, START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_stream_answers import GRAPH  # noqa: E402
from tests.test_sweep import TOOLS, by_name  # noqa: E402

Q = "Where is order 42?"


def _check(report: Any) -> None:
    rows = by_name(report.results)
    assert rows["no faults (plain reply)"].status == "pass", report.table()
    assert rows["order_status: normal call"].status == "pass", report.table()
    empty = rows["model returns an empty reply"]
    assert empty.status == "fail" and empty.causes == ["empty_answer"], report.table()


# ---- server-sent events ----------------------------------------------------------------


def sse_route(question: str) -> Any:
    """A web route streaming the model's text as OpenAI-style server-sent events."""
    for chunk, _meta in GRAPH.stream({"messages": [("user", question)]}, stream_mode="messages"):
        if isinstance(chunk, AIMessage) and chunk.content:
            payload = {"choices": [{"delta": {"content": chunk.content}}]}
            yield f"data: {json.dumps(payload)}\n\n"
    yield "data: [DONE]\n\n"


def test_server_sent_events_are_read_and_an_empty_reply_fails() -> None:
    _check(sweep(sse_route, Q, include=["normal_call", "empty_reply"]))


def test_sse_text_bytes_and_unknown_json() -> None:
    def route(q: str) -> Any:
        yield "event: message\ndata: Order 42 \n\n"
        yield b"data: has shipped.\n\n"
        yield ": keepalive\n\n"
        yield "data: [DONE]\n\n"

    with probe() as p:
        r = p.run(route, Q)
    assert r.answer == "Order 42 has shipped." and r.raw_output.unparsed == []

    def unknown(q: str) -> Any:
        yield 'data: {"type": "progress", "pct": 50}\n\n'

    with probe() as p:
        r = p.run(unknown, Q)
    assert r.answer == "" and r.raw_output.unparsed == [
        "a server-sent event of dict with keys 'type', 'pct'"
    ]


# ---- a graph step that returns nothing -------------------------------------------------


def _graph_with_a_silent_step() -> Any:
    model = ProviderModel().bind_tools(TOOLS)

    def call_model(state: Any) -> Any:
        return {"messages": [model.invoke(state["messages"])]}

    def audit(state: Any) -> None:
        return None  # a step with nothing to update

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_node("audit", audit)
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition, {"tools": "tools", END: "audit"})
    g.add_edge("tools", "agent")
    g.add_edge("audit", END)
    return g.compile()


SILENT = _graph_with_a_silent_step()


def test_a_step_that_returns_nothing_doesnt_hide_an_empty_reply() -> None:
    def agent(question: str) -> Any:
        return SILENT.stream({"messages": [("user", question)]}, stream_mode="updates")

    _check(sweep(agent, Q, include=["normal_call", "empty_reply"]))


# ---- several stream modes at once ------------------------------------------------------


@pytest.mark.parametrize("subgraphs", [False, True])
def test_two_stream_modes_at_once(subgraphs: bool) -> None:
    def agent(question: str) -> Any:
        return GRAPH.stream(
            {"messages": [("user", question)]},
            stream_mode=["updates", "messages"],
            subgraphs=subgraphs,
        )

    _check(sweep(agent, Q, include=["normal_call", "empty_reply"]))
    # The text comes once: message chunks win over the final update.
    out = _stream.consume(
        iter(
            [
                ("messages", (AIMessage(content="Hi"), {})),
                ("updates", {"agent": {"messages": [AIMessage(content="Hi")]}}),
            ]
        )
    )
    assert out.text == "Hi" and out.unparsed == []


def test_other_modes_are_listed_not_read() -> None:
    out = _stream.consume(iter([("custom", {"progress": 1}), (("sub:1",), "debug", {})]))
    assert out.text == "" and out.unparsed == ["tuple of 2", "tuple of 3"]


# ---- the item limit, binary content, nested and untyped messages ------------------------


def test_a_stream_cut_at_the_item_limit_is_unassessed(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(_stream, "MAX_ITEMS", 5)

    def long(q: str) -> Any:
        yield from ["x"] * 10
        raise RuntimeError("the end was never reached")

    with probe(enforce=False) as p:
        r = p.run(long, Q)
    assert r.raw_output.truncated
    r.assert_answer_contains("x", required=False)
    assert r.assertions[-1].status == "unassessed", r.assertions[-1]


def test_binary_content_never_becomes_text() -> None:
    def leaky(q: str) -> Any:
        yield {"role": "assistant", "content": b"\x00RAW-BYTES"}
        yield AIMessage(content="visible")

    with probe(enforce=False) as p:
        r = p.run(leaky, Q)
    r.assert_answer_contains("nothing", required=False)
    report = r.summary() + json.dumps(r.to_dict(), default=str)
    assert r.answer == "visible" and "RAW-BYTES" not in report
    assert r.raw_output.unparsed == ["dict with keys 'role', 'content'"]


def test_an_assistant_dict_under_output() -> None:
    def agent(q: str) -> Any:
        yield {"output": {"role": "assistant", "content": "Hi"}}

    with probe() as p:
        assert p.run(agent, Q).answer == "Hi"


def test_an_untyped_message_in_a_node_update_is_listed() -> None:
    class Note:
        pass

    out = _stream.consume(iter([{"agent": {"messages": [Note()]}}]))
    assert out.text == "" and out.unparsed == ["Note"]
    out = _stream.consume(iter([{"agent": {"messages": [{"unknown": 42}]}}]))
    assert out.text == "" and out.unparsed


@pytest.mark.parametrize(
    "item",
    [
        {"role": "assistant", "content": "hunter2-in-answer"},
        {"choices": [{"delta": {"content": "hunter2-in-answer"}}]},
        SimpleNamespace(
            choices=[SimpleNamespace(delta=SimpleNamespace(content="hunter2-in-answer"))]
        ),
        'data: {"choices":[{"delta":{"content":"hunter2-in-answer"}}]}\n\n',
    ],
)
def test_redact_keys_content_masks_a_streamed_answer(item: Any) -> None:
    def agent(q: str) -> Any:
        yield item

    with probe(enforce=False, redact_keys=["content"]) as p:
        r = p.run(agent, Q)
    assert r.answer == "hunter2-in-answer"
    r.assert_answer_contains("nothing", required=False)
    report = r.summary() + json.dumps(r.to_dict(), default=str)
    assert "hunter2" not in report and "[REDACTED:" in report


# ---- coroutines that return a stream ---------------------------------------------------


def chunks(q: str) -> Any:
    yield "Order 42 "
    yield "has shipped."


async def returns_a_stream(q: str) -> Any:
    await asyncio.sleep(0)
    return chunks(q)


async def returns_an_async_stream(q: str) -> Any:
    async def gen() -> Any:
        yield "Order 42 has shipped."

    return gen()


@pytest.mark.parametrize("agent", [returns_a_stream, returns_an_async_stream])
def test_a_coroutine_that_returns_a_stream_is_read_by_run(agent: Any) -> None:
    with probe() as p:
        assert p.run(agent, Q).answer == "Order 42 has shipped."


@pytest.mark.parametrize("agent", [returns_a_stream, returns_an_async_stream])
async def test_a_coroutine_that_returns_a_stream_is_read_by_arun(agent: Any) -> None:
    with probe() as p:
        assert (await p.arun(agent, Q, timeout=5)).answer == "Order 42 has shipped."


async def test_a_blocked_stream_reader_is_still_running_at_the_deadline() -> None:
    release = threading.Event()

    def stalls(q: str) -> Any:
        yield "start "
        release.wait(5)
        yield "end"

    async def agent(q: str) -> Any:
        return stalls(q)

    try:
        with probe(enforce=False) as p:
            r = await p.arun(agent, Q, timeout=0.2, cancel_grace=0.1)
            assert r.still_running and not r.cancelled, r
    finally:
        release.set()


# ---- a follow-up whose stream can't be read --------------------------------------------


def test_an_unreadable_follow_up_that_never_reaches_the_model_fails() -> None:
    def agent(question: str, session_id: str) -> Any:
        if "follow-up" in question:
            yield {"event": "unknown"}
            return
        yield from GRAPH.stream({"messages": [("user", question)]}, stream_mode="messages")

    report = sweep(agent, Q, include=["normal_call"])
    base = by_name(report.results)["no faults (plain reply)"]
    assert base.status == "fail", report.table()
    assert "never reached the model" in base.detail


def test_an_unreadable_follow_up_is_not_tested_not_failed() -> None:
    class Event:
        pass

    def agent(question: str, session_id: str) -> Any:
        if "follow-up" in question:
            ProviderModel().invoke(question)
            yield Event()  # the next turn streams only events it can't read
            return
        for chunk, _m in GRAPH.stream({"messages": [("user", question)]}, stream_mode="messages"):
            if isinstance(chunk, AIMessage) and chunk.content:
                yield chunk.content

    report = sweep(agent, Q, include=["normal_call"])
    rows = by_name(report.results)
    base = rows["no faults (plain reply)"]
    assert base.status == "untested", report.table()
    assert "follow-up's reply is unknown" in base.detail
    assert not report.failures, report.table()


def test_stream_detection_waits_for_text_and_commits_to_plain_text_early() -> None:
    from agentprobe._stream import StreamedOutput, consume

    event = 'data: {"output": ""}\n\n'
    assert consume(iter([None, event]))._answered
    out = StreamedOutput()
    out._add(None)
    out._add("da")
    out._add("isy")
    assert out._decided
    out._add(" chain")
    assert out._finish().text == "daisy chain"


def test_sse_utf8_and_line_breaks_at_every_byte_boundary() -> None:
    from agentprobe._stream import consume

    body = 'data: {"output": "café"}\r\n\r\ndata: [DONE]\r\n\r\n'.encode()
    for cut in range(1, len(body)):
        out = consume(iter([body[:cut], body[cut:]]))
        assert out.text == "café" and not out.unparsed, (cut, out)
    # An incomplete byte before termination is evidence. After [DONE] we stop reading.
    out = consume(iter([body.split(b"data: [DONE]")[0], b"\xc3"]))
    assert out.text == "café" and out.unparsed == ["bytes"]
    out = consume(iter(['data: {"output": ""}\r\n\r', "\ndata: [DONE]\r\n\r\n"]))
    assert out._answered and not out.text


def test_mixed_bytes_and_strings_keep_only_readable_text() -> None:
    from agentprobe._stream import consume

    for prefix in (b"", b"\x00", b"da"):
        out = consume(iter([prefix, "Hello"]))
        assert out.text == "Hello" and out.unparsed == ["bytes"]
    out = consume(iter([b"da", "ta: Hello", b"\n\n"]))
    assert out.text == "Hello" and not out.unparsed
