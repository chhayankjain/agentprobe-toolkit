"""Agents that stream their answer: generators, async generators, LangGraph streams (#285)."""

from __future__ import annotations

import asyncio
import time
from typing import Any

import pytest

from agentprobe._stream import StreamedOutput
from agentprobe.testing import probe


def chunks(q: str) -> Any:
    yield "Order 42 "
    yield None  # ignored
    yield "has shipped."


async def achunks(q: str) -> Any:
    yield "Order 42 "
    await asyncio.sleep(0)
    yield "has shipped."


def test_a_generator_answer_is_read() -> None:
    with probe() as p:
        r = p.run(chunks, "Where is 42?")
    assert r.answer == "Order 42 has shipped."
    assert isinstance(r.raw_output, StreamedOutput)
    assert r.raw_output.unparsed == []


def test_an_async_generator_answer_is_read() -> None:
    with probe() as p:
        r = p.run(achunks, "Where is 42?")
    assert r.answer == "Order 42 has shipped."


async def test_arun_reads_both_kinds() -> None:
    with probe() as p:
        assert (await p.arun(chunks, "q")).answer == "Order 42 has shipped."
        assert (await p.arun(achunks, "q", timeout=5)).answer == "Order 42 has shipped."


def test_unknown_items_are_never_turned_into_text() -> None:
    class Event:
        pass

    def events(q: str) -> Any:
        yield {"event": "on_chain_start", "data": {}}
        yield Event()
        yield b"\x00RAW-BYTES"  # not server-sent events: never decoded
        yield b"data: \xff\xfe\n\n"  # not UTF-8

    with probe() as p:
        r = p.run(events, "q")
    assert r.answer == ""
    assert r.raw_output.unparsed == [
        "dict with keys 'event', 'data'",
        "Event",
        "bytes",
        "bytes",
    ]


def test_a_stream_that_stops_sending_hits_the_deadline() -> None:
    def stalls(q: str) -> Any:
        yield "Checking"
        time.sleep(3)
        yield " done."

    with probe() as p:
        r = p.run(stalls, "q", timeout=0.5)
    assert r.deadline_exceeded


async def test_an_async_stream_that_stops_sending_is_cancelled() -> None:
    async def stalls(q: str) -> Any:
        yield "Checking"
        await asyncio.sleep(5)
        yield " done."

    with probe() as p:
        r = await p.arun(stalls, "q", timeout=0.3)
    assert r.deadline_exceeded and r.cancelled


def test_an_exception_mid_stream_is_the_agent_exception() -> None:
    def breaks(q: str) -> Any:
        yield "Part"
        raise RuntimeError("stream broke")

    with probe() as p:
        r = p.run(breaks, "q")
    assert isinstance(r.exception, RuntimeError)
    assert r.answer is None


def test_openai_style_dicts_keep_only_the_assistant() -> None:
    def deltas(q: str) -> Any:
        yield {"role": "assistant", "content": "Hi"}
        yield {"role": "tool", "content": "secret tool output"}
        yield {"role": "assistant", "content": " there"}

    with probe() as p:
        assert p.run(deltas, "q").answer == "Hi there"


# ---- LangGraph ------------------------------------------------------------------------

langgraph = pytest.importorskip("langgraph")

from langgraph.graph import START, MessagesState, StateGraph  # noqa: E402
from langgraph.prebuilt import ToolNode, tools_condition  # noqa: E402

from agentprobe.sweep import sweep  # noqa: E402
from tests.test_intercept import ProviderModel  # noqa: E402
from tests.test_sweep import TOOLS, by_name  # noqa: E402


def _graph() -> Any:
    model = ProviderModel().bind_tools(TOOLS)

    def call_model(state: Any) -> Any:
        return {"messages": [model.invoke(state["messages"])]}

    g = StateGraph(MessagesState)
    g.add_node("agent", call_model)
    g.add_node("tools", ToolNode(TOOLS, handle_tool_errors=True))
    g.add_edge(START, "agent")
    g.add_conditional_edges("agent", tools_condition)
    g.add_edge("tools", "agent")
    return g.compile()


GRAPH = _graph()


def by_mode(mode: str) -> Any:
    def agent(question: str) -> Any:
        return GRAPH.stream({"messages": [("user", question)]}, stream_mode=mode)

    return agent


@pytest.mark.parametrize("mode", ["updates", "values", "messages"])
def test_each_langgraph_stream_mode_gives_the_reply(mode: str) -> None:
    report = sweep(by_mode(mode), "Where is order 42?", include=["normal_call", "empty_reply"])
    rows = by_name(report.results)
    assert rows["no faults (plain reply)"].status == "pass", rows
    assert rows["order_status: normal call"].status == "pass"
    # An empty model reply is an empty answer in every mode, not a pass on stream events.
    assert rows["model returns an empty reply"].status == "fail"
    assert rows["model returns an empty reply"].causes == ["empty_answer"]


def test_a_stream_the_sweep_cannot_read_is_not_tested() -> None:
    def events(question: str) -> Any:
        yield from GRAPH.stream({"messages": [("user", question)]}, stream_mode="debug")

    report = sweep(events, "Where is order 42?", include=["normal_call"])
    baseline = by_name(report.results)["no faults (plain reply)"]
    assert baseline.status == "untested", baseline
    assert "can't read" in baseline.detail


@pytest.mark.parametrize("shape", ["json", "object", "interleaved", "sse", "duplicate-index"])
def test_choices_are_never_joined_into_one_answer(shape):
    from types import SimpleNamespace

    from agentprobe.sweep import _unread_stream

    def agent():
        choices = [
            dict(index=0, delta=dict(content="red")),
            dict(index=1, delta=dict(content="blue")),
        ]
        if shape == "duplicate-index":
            choices[1]["index"] = 0
        if shape in ("json", "duplicate-index"):
            yield dict(choices=choices)
        elif shape == "object":
            yield SimpleNamespace(
                choices=[
                    SimpleNamespace(index=c["index"], delta=SimpleNamespace(**c["delta"]))
                    for c in choices
                ]
            )
        elif shape == "sse":
            import json

            yield "data: " + json.dumps(dict(choices=choices)) + "\n\n"
        else:
            for c in choices:
                yield dict(choices=[c])

    with probe() as p:
        result = p.run(agent)
        assert not result.answer
        assert "choices" in _unread_stream(result)
        result.assert_answer_contains("redblue", required=False)
        assert result.assertions[-1].status == "unassessed"


@pytest.mark.parametrize("use_async", [True, False])
async def test_done_ends_the_answer_but_the_app_runs_to_its_end(use_async):
    saved = []

    def chunks():
        yield "data: red\n\ndata: [DO"
        yield "NE]\n\ndata: blue\n\n"
        yield "data: green\n\n"
        saved.append("conversation")  # what many apps do after the last event

    async def async_chunks():
        for item in chunks():
            yield item

    with probe() as p:
        result = await p.arun(async_chunks) if use_async else p.run(chunks)
        assert result.answer == "red" and result.exception is None
        assert saved == ["conversation"]
